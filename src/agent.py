from dataclasses import dataclass
import json
from datetime import date
from openai import OpenAI, OpenAIError
from openai.types.chat import (
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
)

from src.db import TaskDatabase
from src.guardrails import check_input_guardrail
from src.logger import setup_logger
from src.tools import execute_tool, get_tool_schemas

logger = setup_logger()


@dataclass(frozen=True)
class AssistantResult:
    reply: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    steps: int
    tools_used: list[str]
    blocked_by_guardrail: bool = False


def build_system_prompt() -> str:
    today = date.today().isoformat()
    return (
        "You are a strictly scoped Daily-Life Task Assistant.\n"
        f"Today's date is {today}.\n"
        "ALLOWED CAPABILITIES ONLY:\n"
        "1. Add a task or reminder using the add_task tool.\n"
        "2. List tasks or count overdue tasks using the list_tasks tool.\n"
        "STRICT REFUSAL RULE:\n"
        "- Refuse ALL requests outside task management (such as writing emails, coding, summarizing, trivia, or general advice).\n"
        "- When refusing, reply in 1-2 short sentences: state that you only manage tasks and reminders, and offer to add or list tasks.\n"
        "- Never write email templates, code, or essays.\n"
        "- Only pass due_date in YYYY-MM-DD format when the user gives or implies a date.\n"
        "- Never guess task lists or counts. Always rely on tool results."
    )


class TaskAssistant:
    def __init__(
        self,
        client: OpenAI,
        model: str,
        db: TaskDatabase,
        max_steps: int = 5,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        self.client = client
        self.model = model
        self.db = db
        self.max_steps = max_steps
        self.tools = get_tool_schemas()

    def run(self, user_message: str) -> str:
        return self.run_with_meta(user_message).reply

    def run_with_meta(self, user_message: str) -> AssistantResult:
        logger.info("User request | text=%s", user_message)

        # Layer 1: Deterministic Python input guardrail (0 tokens spent).
        guard = check_input_guardrail(user_message)
        if not guard.allowed:
            reason = guard.reason or "Request blocked by input guardrail."
            logger.warning("Guardrail blocked input | reason=%s", reason)
            return AssistantResult(
                reply=reason,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                steps=0,
                tools_used=[],
                blocked_by_guardrail=True,
            )

        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": user_message},
        ]

        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        tools_used: list[str] = []

        for step in range(1, self.max_steps + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.tools,
                    tool_choice="auto",
                )
            except OpenAIError as exc:
                logger.exception("LLM API error | step=%s | error=%s", step, exc)
                return AssistantResult(
                    reply="Sorry, I could not reach the AI service right now.",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    steps=step,
                    tools_used=tools_used,
                )

            usage = getattr(response, "usage", None)
            if usage is not None:
                prompt_tokens += usage.prompt_tokens or 0
                completion_tokens += usage.completion_tokens or 0
                total_tokens += usage.total_tokens or 0

            if not response.choices:
                logger.error("LLM response contained no choices | step=%s", step)
                return AssistantResult(
                    reply="Sorry, the AI service returned an invalid response.",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    steps=step,
                    tools_used=tools_used,
                )

            choice = response.choices[0]
            message = choice.message
            logger.info(
                "LLM step | step=%s | finish_reason=%s",
                step,
                choice.finish_reason,
            )

            if not message.tool_calls:
                final_reply = message.content or "Done."
                logger.info(
                    "Assistant reply | tokens_total=%s | text=%s",
                    total_tokens,
                    final_reply,
                )
                return AssistantResult(
                    reply=final_reply,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    steps=step,
                    tools_used=tools_used,
                )

            function_calls: list[ChatCompletionMessageFunctionToolCall] = []
            # Validate the whole batch before running tools to avoid partial
            # side effects if the provider returns an unsupported call type.
            for tool_call in message.tool_calls:
                if tool_call.type != "function":
                    logger.error("Unsupported tool call type: %s", tool_call.type)
                    return AssistantResult(
                        reply="Sorry, the AI service returned an invalid response.",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        steps=step,
                        tools_used=tools_used,
                    )
                function_calls.append(tool_call)

            function_tool_calls: list[ChatCompletionMessageFunctionToolCallParam] = [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
                for tool_call in function_calls
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": function_tool_calls,
                }
            )

            for tool_call in function_calls:
                tools_used.append(tool_call.function.name)
                tool_output = execute_tool(
                    db=self.db,
                    tool_name=tool_call.function.name,
                    raw_arguments=tool_call.function.arguments,
                )
                messages.append(
                    {
                        "role": "tool",
                        # Match the output to the request that produced it.
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_output),
                    }
                )

        logger.warning("Max steps reached without a final answer.")
        return AssistantResult(
            reply="I reached the maximum number of tool steps without a final answer.",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            steps=self.max_steps,
            tools_used=tools_used,
        )


# Mini-exercises:
# 1. Test a response containing two valid function calls in the same step.
# 2. Add a specific user-safe message for API timeouts.
