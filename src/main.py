import os
from src.agent import TaskAssistant
from src.config import create_client, get_settings
from src.db import TaskDatabase

MUTED_GRAY = "\033[90m"
RESET_COLOR = "\033[0m"


def main() -> None:
    if os.name == "nt":
        os.system("")

    settings = get_settings()
    client = create_client(settings)
    db = TaskDatabase("tasks.db")
    assistant = TaskAssistant(client=client, model=settings.model, db=db)

    print("Daily-Life Command Assistant is ready.")
    print("Type your request, or type 'exit' to quit.")

    # Keep terminal input separate from the assistant so the core is testable.
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        result = assistant.run_with_meta(user_input)
        print(f"Assistant: {result.reply}")
        print(
            f"{MUTED_GRAY}[tokens: in={result.prompt_tokens}, "
            f"out={result.completion_tokens}, total={result.total_tokens} "
            f"| steps={result.steps}]{RESET_COLOR}"
        )


if __name__ == "__main__":
    main()


# Mini-exercises:
# 1. Add a /help command that prints examples without calling the model.
# 2. Add a command that prints the local task count.
