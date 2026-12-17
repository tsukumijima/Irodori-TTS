"""
チェックポイントの入力上限を超えたときの例外。
"""


class InputLimitExceededError(ValueError):
    """
    入力がチェックポイントの学習時上限を超えたことを表す。
    """

    def __init__(self, *, name: str, actual: int, limit: int) -> None:
        """
        超過した入力項目と上限を保持する。

        Args:
            name (str): 入力項目名
            actual (int): 実際の入力サイズ
            limit (int): 許容される上限
        """

        super().__init__(
            f"Input limit exceeded: {name}={actual}, limit={limit} (truncation is disabled)."
        )
        self.name = name
        self.actual = actual
        self.limit = limit
