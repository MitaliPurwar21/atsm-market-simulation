# ATSM Training Bugs - April 7, 2026

## Bug 1: FIXED ✅
**Issue:** KeyError in orderbook.py line 187
**Root cause:** Race condition - order exists in `_order_index` but not `_order_side` (already filled/removed)
**Fix:** Added defensive check before accessing `_order_side`
**Location:** Committed on branch `aadi-zoo-training`
**Status:** Smoke and sanity tests pass with fix

## Bug 2: CRITICAL ❌
**Issue:** Infinite initialization loop with default.yaml
**Evidence:** 
- Ran for 7.5 hours, generated 667K log lines
- Never started zoo RL training
- Stuck repeating population creation and correlation matrix warnings
- Small configs (smoke, sanity) complete in seconds

**Hypothesis:** Scaling bug in initialization - likely in:
- Population creation logic
- Environment setup
- Correlation matrix calculation

**Test Results:**
- ✅ Smoke (200 zoo steps): Completes in 13s, Sharpe 0.196
- ✅ Sanity (200 zoo steps): Completes in 8s, Sharpe 0.503
- ❌ Default (600K zoo steps): Infinite loop

**Next steps:** Need help debugging the initialization scaling issue
