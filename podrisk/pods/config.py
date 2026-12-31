"""Validated platform settings. Every risk limit lives here."""
from pydantic import BaseModel, Field, model_validator


class Config(BaseModel):
    start: str = "2015-01-01"
    capital: float = Field(500e6, gt=0)
    lookback: int = Field(252, ge=60)
    rebalance: int = Field(21, ge=1)
    cost_bps: float = Field(3.0, ge=0)          # one-way trading cost
    borrow_bps: float = Field(40.0, ge=0)       # annual short borrow
    target_vol: float = Field(0.08, gt=0)
    kelly: float = Field(0.25, gt=0, le=1)
    max_pod: float = Field(1.0, gt=0)
    max_leverage: float = Field(2.0, gt=0)      # gross of the netted book
    participation: float = Field(0.05, gt=0, le=1)
    liquidation_days: float = Field(2, gt=0)
    prior_sd: float = Field(0.5, gt=0)          # prior dispersion of true Sharpe
    corr_shrink: float = Field(0.3, ge=0, le=1)
    crowd_penalty: float = Field(0.25, ge=0)
    soft_dd: float = Field(0.05, gt=0)
    hard_dd: float = Field(0.10, gt=0)
    firm_dd: float = Field(0.08, gt=0)
    cooloff: int = Field(21, ge=1)
    probation: int = Field(42, ge=1)

    @model_validator(mode="after")
    def check(self):
        if self.soft_dd >= self.hard_dd:
            raise ValueError("soft_dd must be smaller than hard_dd")
        return self
