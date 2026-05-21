A from-scratch quantitative options pricing library built as a structured research project.
Implements the Black-Scholes analytical framework (pricing, Greeks, no-arbitrage bounds, and a
Brent/Newton implied volatility solver) alongside a Monte Carlo engine with pathwise and
likelihood-ratio Greeks. Market data is pulled from yfinance and used to construct and
visualise the implied volatility surface in 3-D with Plotly. Extensions would add Heston
stochastic volatility pricing via Carr-Madan FFT, Dupire local volatility via Gatheral's
formula applied to the IV surface, Longstaff-Schwartz LSM for American options, and
Quasi-Monte Carlo variance reduction with Sobol sequences.
