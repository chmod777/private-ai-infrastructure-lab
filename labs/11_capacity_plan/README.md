# 11 · Capacity plan

## Will another server fit in the rack?

A rack has two limits here. Height is measured in rack units (U), and the power available to the equipment is measured in kilowatts (kW). This example starts with 12U and 4 kW free.

![0.57 kW Power left in year three. Share of available capacity used (%). Rack height 67, Power 86](overview.svg)

The plan grows from 100 users on two servers in year one to 144 users on three servers in year three. The expanded setup occupies 8U and draws a planned 3.43 kW. That leaves 4U and 0.57 kW.

Power is the tighter constraint. Before ordering another server, check its peak draw and cooling needs. The third server is a planning assumption. A load test would tell us whether demand actually requires it.

[Yearly capacity](results/capacity.csv) · [Items to verify](results/quote_register.csv)

## Explore the files

CPU · No paid calls.

[Notebook](11_capacity_plan.ipynb) · [Python source](11_capacity_plan.py) · [Recorded results](results/) · [All labs](../../README.md)
