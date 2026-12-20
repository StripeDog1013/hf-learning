from config import OUTPUT_DIR, create_dirs
from hf_learning.utils import print_header, save_log


def format_messages(
    messages: list[dict],
) -> str:

    lines = []

    for message in messages:

        role = message.get(
            "role",
            "unknown",
        )

        content = message.get(
            "content",
            "",
        )

        lines.append(
            f"[{role}]\n{content}"
        )

    return "\n\n".join(lines)


if __name__ == "__main__":

    create_dirs()

    print_header("utils.py Test")

    sample_messages = [
        {
            "role": "user",
            "content": "現在時刻を教えて",
        },
        {
            "role": "assistant",
            "content": "ツールを使って確認します。",
        },
    ]

    print(
        format_messages(sample_messages)
    )

    log_path = save_log(
        sample_messages,
        OUTPUT_DIR,
        prefix="utils_test",
    )

    print(f"\nSaved log: {log_path}")

    print("\nutils.py test finished.")