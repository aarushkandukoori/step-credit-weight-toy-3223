# How Much to Trust a Local Step Advantage, a Toy Sweep

On synthetic anchor-state rollouts, the fixed weight that best matches the latent step advantage moves from high to near zero as downstream randomness grows, so no single weight fits every state.

Inspired by Wang et al., AdaStep: Adaptive Step Credit Weighting for Agentic Reinforcement Learning (arXiv:2610.03223). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/step-credit-weight-toy-3223/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Best weight on local advantage, decisive state | 0.8103 |
| Best weight on local advantage, moderate state | 0.09 |
| Best weight on local advantage, weak state | 0.0094 |
| Best weight on local advantage, irrelevant state | 0.0 |
| Single pooled weight shared by all state types | 0.2988 |
| Variance share explained by action, decisive (fraction) | 0.6744 |
| Variance share explained by action, moderate (fraction) | 0.076 |
| Variance share explained by action, weak (fraction) | 0.0078 |
| Opposite-sign advantage rate, moderate (fraction) | 0.3507 |
| Opposite-sign advantage rate, weak (fraction) | 0.4487 |
| Error ratio, pooled vs own best weight, decisive (x) | 1.8252 |
| Error ratio, pooled vs own best weight, weak (x) | 8.5152 |

- In this toy run, the action explained a share of 0.674 of the local advantage variance at the decisive state, and the error-minimizing weight there was 0.810.
- As the action mattered less, the best weight on the local advantage fell: 0.090 for the moderate state, 0.009 for the weak state and 0.000 for the irrelevant state.
- Local advantages pointed the opposite way from the true step advantage more often as the action mattered less, at a rate of 0.048 for decisive, 0.351 for moderate and 0.449 for weak.
- One pooled weight of 0.299 shared by all state types gave an error 1.83 times the own-best error at the decisive state and 8.52 times at the weak state.
- Full trust (a weight of 1) gave an error of 0.07411 at the weak state, compared with 0.00083 at that state's best weight.

## Limits

- This is a toy illustration on synthetic data that the code generates, with one seed (seed 0), so the exact numbers would shift with other seeds or settings.
- It does not use the paper's data, tasks or models. It is not a test of their method and says nothing about their published results.
- The four state types and the simple success and length model are hand-picked simplifications, not real agent rollouts.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
