class AppError(Exception):
    # 业务层使用的可预期错误。HTTP 层用它决定状态码，Agent 工具层用它生成错误回执。
    def __init__(self, code: str, message: str, status_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code

    def detail(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}
