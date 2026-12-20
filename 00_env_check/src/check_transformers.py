import transformers

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


def main() -> None:
    print("=== Transformers Check ===")
    print(f"Transformers version: {transformers.__version__}")

    print("\nImports OK")
    for component in (AutoTokenizer, AutoModelForCausalLM, pipeline):
        print(f"{component.__name__}: OK")


if __name__ == "__main__":
    main()
