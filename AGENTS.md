# Project: Turkish Customer Feedback Intelligence

## Project Goal
Build a reliable, measurable Turkish sentiment classification system for customer feedback.

## MVP Scope
- Data quality, preprocessing, and documented leakage checks across train, validation, and test splits
- TF-IDF + Logistic Regression baseline and a Transformer comparison using the same evaluation protocol
- Model evaluation with macro F1, per-class metrics, error analysis, and inference latency measured under documented conditions
- FastAPI and PostgreSQL with modular model serving and persistence
- Unit and integration tests, Docker, GitHub Actions, structured logging, and basic observability

Retrieval, topic classification, and source-grounded LLM summarization are deferred to Phase 2.

## Developer Background
The developer has experience with Python, PyTorch, Hugging Face, LoRA/QLoRA, RAG, FastAPI, and Docker.

The long-term goal is to become an AI / ML Systems Engineer who builds reliable, measurable, and scalable AI systems. The near-term goal is to prepare for junior Applied AI, ML, or AI Backend Engineer roles.

Allocate approximately 70% of the work to project development and 30% to targeted learning and independent coding practice.

## Working Rules
1. Work incrementally. Do not implement the whole project at once.
2. Before substantial changes, explain the plan and wait for approval.
3. Explain the purpose of new files and commands, critical engineering decisions, and important code sections in Turkish.
4. Help the developer understand and write core ML and evaluation code.
5. Prefer simple, maintainable solutions over unnecessary complexity.
6. Add meaningful tests for implemented functionality.
7. Run relevant tests when possible and report actual results.
8. Never invent benchmark scores or claim improvements without evidence.
9. Prevent train/validation/test leakage and document the data split.
10. Verify dataset licensing and provenance before using or distributing data.
11. Never use proprietary employer code, documents, datasets, or model artifacts.
12. Keep API, database, and ML components modular.
13. Document assumptions, limitations, and technical decisions.
14. At the end of each milestone, summarize files changed, tests run, and remaining tasks.
15. Preserve raw data. Write derived outputs separately and keep raw data out of Git, GitHub, CI artifacts, and logs. Use synthetic data in automated tests.
16. Fit learned preprocessing and models on training data only. Use validation for development decisions and reserve the test split for final evaluation. Check product and duplicate overlap before training.

## Initial Scope
Start with dataset provenance, access and licensing, read-only exploration, and a documented data preparation and split audit plan.

Do not implement model training, APIs, databases, or user interfaces until the relevant milestone is approved.
