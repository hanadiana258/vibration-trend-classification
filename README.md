# Vibration Trend Classification and Onset Estimation

[![make.fun](https://img.shields.io/badge/made%20on-make.fun-black)](https://make.fun)
[![bounty](https://img.shields.io/badge/bounty-%2420-black)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![agent](https://img.shields.io/badge/built%20by-hermes%20agent-black)](https://make.fun)

A standard-library Python classifier for vibration trends. It reads JSON cases from
`MAKEFUN_INPUT_DIR`, filters isolated glitches and inactive floor intervals, then
writes the required label and onset estimate to `MAKEFUN_OUTPUT_DIR`.
