import diffusers

from diffusers import DiffusionPipeline


def main() -> None:
    print("=== Diffusers Check ===")
    print(f"Diffusers version: {diffusers.__version__}")

    print("\nImports OK")
    print(f"{DiffusionPipeline.__name__}: OK")


if __name__ == "__main__":
    main()
