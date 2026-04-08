"""
Temporary pipeline health check script.
Run: python test_pipeline.py
"""
from dotenv import load_dotenv
load_dotenv()

import sys

print("=== PIPELINE HEALTH CHECK ===\n")

# 1. Config
from core.config import Config
Config.validate()
print(f"[1] Config       OK  | mode={Config.TRADE_MODE} | symbol={Config.SYMBOL}")

# 2. Data Agent
from agents.data_agent import DataAgent
da = DataAgent()
market = da.fetch()
if not market:
    print("[2] DataAgent    FAIL")
    sys.exit(1)
print(f"[2] DataAgent    OK  | price={market['price']:.2f} | candles={len(market['ohlcv'])} | {market['timestamp']}")

# 3. Technical Agent
from agents.technical_agent import TechnicalAgent
ta_agent = TechnicalAgent()
tech = ta_agent.analyse(market)
if not tech:
    print("[3] TechnicalAgent FAIL")
    sys.exit(1)
print(
    f"[3] Technical    OK  | RSI={tech['rsi']:.2f} | EMA_fast={tech['ema_fast']:.4f} "
    f"| EMA_slow={tech['ema_slow']:.4f} | signal={tech['signal']} | cross={tech['crossover']}"
)

# 4. Strategy Agent
from agents.strategy_agent import StrategyAgent
sa = StrategyAgent()
proposal = sa.decide(tech, market)
if not proposal:
    print("[4] StrategyAgent FAIL")
    sys.exit(1)
print(
    f"[4] Strategy     OK  | action={proposal['action']} | entry={proposal['entry']:.4f} "
    f"| SL={proposal['stop_loss']:.4f} | TP={proposal['take_profit']:.4f}"
)

# 5. Risk Agent
from agents.risk_agent import RiskAgent
ra = RiskAgent()
risk = ra.validate(proposal)
print(f"[5] RiskAgent    OK  | approved={risk['approved']} | reason={risk['reason']}")

# 6. Executor (paper only)
from core.executor import Executor
ex = Executor()
if risk["approved"]:
    pos = ex.execute(proposal)
    print(f"[6] Executor     OK  | position opened: {pos}")
else:
    print("[6] Executor     OK  | no trade (HOLD or risk block — expected)")

print("\n=== ALL AGENTS HEALTHY ===")
