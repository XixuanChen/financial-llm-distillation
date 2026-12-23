# Three ways to value a synthetic call

All values are in dollars per share. Rates and yields are annual, continuous decimals. Time is in years. The calculations retain full precision until the last displayed digit.

## European Black–Scholes

Take spot and strike 100, volatility 0.20, risk-free rate 0.05, dividend yield zero and time 1. The standardized log-moneyness terms are 0.35 and 0.15. Multiplying the normal probabilities by the respective discounted spot and strike gives a difference of **10.4506**. Put–call parity gives **5.5735** for the put.

## One-step CRR tree

Keep spot, strike and time at 100, 100 and 1. Set both rates to zero and volatility to ln(1.25). The up and down spots are 125 and 80. The call pays 25 or 0. A portfolio of 25/45 shares financed by borrowing 80 × 25/45 replicates those payoffs. Its cost is (100 − 80) × 25/45 = **11.1111**. Backward induction gives the same result. An American tree also compares continuation with immediate exercise at each node.

## Discounted sample payoff

Return to the first contract. Suppose the displayed terminal spots are 85, 100, 105 and 115. The call pays 0, 0, 5 and 15. Discounting the sample average of 5 by exp(−0.05) gives **4.7561**. This is the target for that particular sample. Four observations give a large standard error of 3.3631. The normal approximation is unreliable at this size.

As a separate numerical check, 200,000 risk-neutral paths with PCG64 seed 42 give **10.4634**, standard error **0.0331**, and an approximate 95% interval **[10.3985, 10.5283]**. The solver discounts each payoff, estimates uncertainty with the sample standard deviation divided by the square root of the path count, then adds and subtracts 1.96 standard errors. The independent test suite checks calls and puts against analytic prices over five seeds, with a tolerance of four estimated standard errors per replication.

At expiry all methods use intrinsic value. At zero volatility the path is deterministic. The tree checks every permitted exercise date for an American contract. Inputs require positive spot and strike and nonnegative time and volatility. A depth that would imply a transition probability outside [0, 1] is rejected.
