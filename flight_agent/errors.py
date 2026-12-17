"""Error taxonomy.

The agent loop decides what to do with a failure based on its *kind*, so the
kinds are separate classes rather than one exception with a message:

- ValidationError   -> bad tool input. Returned to the model so it can fix the
                       input or ask the traveler. Recoverable.
- BusinessRuleError -> a valid request the domain says no to (sold out, hold
                       expired). Returned to the model. Recoverable.
- ConsentRequired   -> something tried to confirm a booking without a valid,
                       human-issued consent token. Never expected in normal
                       flow; treated as a guardrail violation -> human handoff.
- ServiceFailure    -> a downstream system broke (payment, supplier). Not the
                       model's job to retry money movement -> human handoff.
- LLMUnavailable    -> the model API is unreachable after SDK retries -> handoff.
- LLMConfigError    -> bad key / bad request shape. A bug, so it is raised loudly.
"""


class AgentError(Exception):
    pass


class ValidationError(AgentError):
    def __init__(self, field: str, message: str):
        self.field = field
        self.message = message
        super().__init__(f"Invalid {field}: {message}")


class BusinessRuleError(AgentError):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


class ConsentRequired(AgentError):
    pass


class ServiceFailure(AgentError):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


class LLMUnavailable(AgentError):
    pass


class LLMConfigError(AgentError):
    pass
