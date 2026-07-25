# =============================================================================
# INTENT CLASSIFICATION CLASS
# =============================================================================


class IntentClassifier:
    def __init__(
        self,
        openai_client=None,
        slm_deployment_name=None,
        max_tokens=16,
        temperature=0.0,
        top_p=1.0,
    ):
        self.openai_client = openai_client
        self.slm_deployment_name = slm_deployment_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p

    def classify_intent(self, user_question):
        """
        Determine whether a question is simple or complex.
        Returns: "simple" or "complex"
        """
        question_lower = user_question.lower()

        # Complex patterns (require deeper reasoning)
        complex_patterns = [
            "compare",
            "contrast",
            "analyze",
            "evaluate",
            "why should",
            "what if",
            "how would",
            "plan",
            "strategy",
            "recommend",
            "suggest",
        ]

        for pattern in complex_patterns:
            if pattern in question_lower:
                return "complex"

        # Simple patterns (greetings and basic facts)
        simple_patterns = [
            "hello",
            "hi",
            "hey",
            "greetings",
            "what is",
            "who is",
            "when is",
            "where is",
            "how are you",
            "thanks",
            "thank you",
        ]

        for pattern in simple_patterns:
            if pattern in question_lower:
                return "simple"

        # Long questions (over 20 words) are likely complex
        if len(user_question.split()) > 20:
            return "complex"

        return "simple"

    def classify_intent_via_slm(self, user_question):
        """
        Use the SLM (Phi-4) to classify intent as simple or complex.
        This is more accurate than keyword matching but adds latency and cost.
        Returns: "simple" or "complex"
        """
        if not self.openai_client or not self.slm_deployment_name:
            raise ValueError(
                "openai_client and slm_deployment_name must be set for SLM classification."
            )

        system_instruction = system_instruction = """You are a classifier, not a chatbot.

Your only task is to classify the user's input.

Output exactly one lowercase word:

simple
complex

These are the only valid outputs. Any other response is incorrect.

Do not answer the user's question.
Do not explain your reasoning.
Do not greet the user.
Do not apologize.
Do not provide additional text, punctuation, or markdown.

Classification rules:

Return "simple" if the user's request:
- Can be answered with a short factual response.
- Is a greeting.
- Asks for a definition.
- Asks for a basic fact.
- Requests a simple instruction.
- Is a yes/no question.
- Requires little or no reasoning.

Return "complex" if the user's request:
- Requires reasoning or analysis.
- Compares two or more things.
- Requests recommendations or planning.
- Contains hypothetical ("what if") scenarios.
- Requires multiple steps.
- Requires current or external information (weather, exchange rates, news, stock prices, live events, etc.).
- Contains multiple unrelated requests.

Remember:
Output exactly one word:
simple
or
complex"""

        system_message = {"role": "system", "content": system_instruction}
        user_message = {"role": "user", "content": user_question}
        messages = [system_message, user_message]

        response = self.openai_client.chat.completions.create(
            model=self.slm_deployment_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )

        classification = response.choices[0].message.content.strip().lower()
        if classification not in ["simple", "complex"]:
            print(
                f"Unexpected classification result: '{classification}'. Defaulting to 'complex'."
            )
            return "complex"

        return classification
