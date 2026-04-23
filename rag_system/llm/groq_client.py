"""Groq API client wrapper."""

from __future__ import annotations

from groq import BadRequestError, Groq

from rag_system import config


def build_user_prompt(context: str, question: str) -> str:
    """Create the grounded user prompt passed to the model."""
    return (
        "Use only the context below to answer the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "If the answer is not explicitly supported by the context, reply with "
        "'I don't know based on the provided documents.'"
    )


class GroqClient:
    """Minimal Groq chat completions wrapper."""

    def __init__(self, api_key: str, model: str = config.GROQ_MODEL) -> None:
        if not api_key:
            raise ValueError("GROQ_API_KEY is required to use the Groq client")

        self.model = model
        self.client = Groq(api_key=api_key)

    def generate(self, prompt: str, system_prompt: str = config.SYSTEM_PROMPT) -> str:
        """Send a grounded prompt to Groq and return the model response."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )
        except BadRequestError as exc:
            error_text = str(exc)
            if "decommissioned" in error_text.lower():
                raise ValueError(
                    "The configured Groq model is decommissioned. "
                    "Set GROQ_MODEL in .env to a supported model such as "
                    "'llama-3.1-8b-instant' or 'llama-3.3-70b-versatile'."
                ) from exc
            raise

        return response.choices[0].message.content.strip()
