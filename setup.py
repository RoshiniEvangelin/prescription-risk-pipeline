from setuptools import setup, find_packages

setup(
    name="mediscript-ai",
    version="1.0.0",
    description="Hybrid ML + LLM pipeline for prescription safety analysis",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "xgboost>=2.0.0",
        "joblib>=1.3.0",
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "pydantic>=2.0.0",
        "httpx>=0.25.0",
    ],
    extras_require={
        "dev": ["pytest", "pytest-asyncio", "black", "ruff", "jupyter", "matplotlib", "seaborn"],
    },
)
