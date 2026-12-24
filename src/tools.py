from datetime import date
from typing import Literal, Optional
from openai.types.chat import ChatCompletionToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.db import TaskDatabase
from src.logger import setup_logger

logger = setup_logger()


# 1. Define strict input rules for add_task.
class AddTaskArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Short task or reminder title.",
    )
    due_date: Optional[str] = Field(
        default=None,
        description="Optional due date in YYYY-MM-DD format.",
    )

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("title cannot be empty or spaces only.")
        return cleaned

    @field_validator("due_date")
    @classmethod
    def due_date_must_be_iso(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        # Parse the date and require its canonical YYYY-MM-DD representation.
        parsed_date = date.fromisoformat(cleaned)
        if parsed_date.isoformat() != cleaned:
            raise ValueError("due_date must use YYYY-MM-DD format.")
        return cleaned


# 2. Define strict input rules for list_tasks.
class ListTasksArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pending", "completed", "all"] = Field(
        default="pending",
        description="Filter tasks by status: pending, completed, or all.",
    )
    overdue_only: bool = Field(
        default=False,
        description="Set to true to return only overdue pending tasks.",
    )


# 3. Build tool definitions for the OpenAI-compatible LLM API.
def get_tool_schemas() -> list[ChatCompletionToolParam]:
    return [
        {
            "type": "function",
            "function": {
                "name": "add_task",
                "description": "Add a new task or reminder to the user task list.",
                "parameters": AddTaskArgs.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_tasks",
                "description": "List tasks from the user task list, or count overdue tasks.",
                "parameters": ListTasksArgs.model_json_schema(),
            },
        },
    ]


# 4. Implement the real Python tool functions.
def add_task(db: TaskDatabase, args: AddTaskArgs) -> dict:
    task = db.insert_task(title=args.title, due_date=args.due_date)
    return {"message": "Task added.", "task": task}


def list_tasks(db: TaskDatabase, args: ListTasksArgs) -> dict:
    tasks = db.fetch_tasks(status=args.status, overdue_only=args.overdue_only)
    return {"count": len(tasks), "tasks": tasks}


# 5. Validate raw JSON arguments and execute the requested tool safely.
def execute_tool(db: TaskDatabase, tool_name: str, raw_arguments: str) -> dict:
    logger.info("Tool call requested | tool=%s | raw_args=%s", tool_name, raw_arguments)
    try:
        # Validate the model-generated JSON before dispatching side-effecting work.
        if tool_name == "add_task":
            validated = AddTaskArgs.model_validate_json(raw_arguments)
            result = add_task(db, validated)
            logger.info("Tool result | tool=%s | result=%s", tool_name, result)
            return {"ok": True, "result": result}

        if tool_name == "list_tasks":
            validated = ListTasksArgs.model_validate_json(raw_arguments)
            result = list_tasks(db, validated)
            logger.info("Tool result | tool=%s | result=%s", tool_name, result)
            return {"ok": True, "result": result}

        error_msg = f"Unknown tool: {tool_name}"
        logger.warning("Tool error | tool=%s | error=%s", tool_name, error_msg)
        return {"ok": False, "error": error_msg}

    except ValidationError as exc:
        error_msg = f"Invalid tool arguments: {exc}"
        logger.warning("Validation error | tool=%s | error=%s", tool_name, error_msg)
        return {"ok": False, "error": error_msg}


if __name__ == "__main__":
    from pathlib import Path

    test_db_file = Path("chunk5_tools_check.db")
    try:
        db = TaskDatabase(str(test_db_file))

        res1 = execute_tool(
            db,
            "add_task",
            '{"title": "Pay electricity bill", "due_date": "2026-12-20"}',
        )
        print("Valid add_task:", res1)

        res2 = execute_tool(db, "list_tasks", '{"overdue_only": true}')
        print("Valid list_tasks:", res2)

        res3 = execute_tool(
            db, "add_task", '{"title": "Bad task", "due_date": "next friday"}'
        )
        print("Invalid due_date:", res3)

        res4 = execute_tool(db, "add_task", '{"title": "Hack", "priority": "high"}')
        print("Extra field:", res4)
    finally:
        test_db_file.unlink(missing_ok=True)


# Mini-exercises:
# 1. Add a complete_task model and reject IDs that are not positive integers.
# 2. Test that unknown fields never reach the database layer.
