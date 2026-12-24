from openai.types.chat import ChatCompletionToolParam

from src.config import create_client, get_settings


def main() -> None:
    # 1. Read settings and create the API connection.
    settings = get_settings()
    client = create_client(settings)

    # 2. Describe one example tool so the model knows its argument shape.
    test_tools: list[ChatCompletionToolParam] = [
        {
            "type": "function",
            "function": {
                "name": "add_task",
                "description": "Add a task to the user task list.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Short task name"}
                    },
                    "required": ["title"],
                    "additionalProperties": False,
                },
            },
        }
    ]

    # 3. Send one request; this probe inspects but does not execute the tool.
    response = client.chat.completions.create(
        model=settings.model,
        messages=[
            {"role": "user", "content": "Add grocery shopping to my task list."}
        ],
        tools=test_tools,
        tool_choice="auto",
    )

    # 4. Inspect whether the model answered or handed off a tool call.
    choice = response.choices[0]
    print("finish_reason:", choice.finish_reason)
    print("text_reply:", choice.message.content)
    print("tool_calls:", choice.message.tool_calls)


if __name__ == "__main__":
    main()


# Mini-exercises:
# 1. Print only the proposed function name and decoded argument JSON.
# 2. Compare this single request with the complete loop in src/agent.py.
