> ARCHIVED · Draft 1 research · Historical results only. Superseded by Draft 4.

# Pass Rush in a Phone Booth | Phase 2B

**The Bayesian turning-acceleration model leads the held-out player comparison.** The acceleration effect also survives earlier censoring. Frame-level prediction works, but the proposed link from Combine turning acceleration to the Transformer trajectory is unsupported.

Every row uses held-out draft years except the cohort-level hazard ratios and Bayesian model diagnostics. Positive ΔLL favors the added model. Scores per snap, time bin and frame have different denominators. The [experiment log](experiment_log.md) defines the methods and limits.

## Interior DT benchmark, 24 players and 6,665 snaps

Model | NLL | Brier | Weighted R² | Slope | Intercept | ΔLL vs mean | ΔLL vs controls
--- | --- | --- | --- | --- | --- | --- | ---
bayes_an | 0.2667485 | 0.0698810 | 0.4745461 | 0.9120662 | -0.2153548 | 2.7300101 | 3.8328768
an | 0.2673005 | 0.0699683 | 0.3235333 | 1.0130149 | 0.0560161 | 2.1779471 | 3.2808139
bayes_force | 0.2673953 | 0.0699677 | 0.3246105 | 0.7966800 | -0.5110466 | 2.0831351 | 3.1860019
levy_an | 0.2678204 | 0.0700414 | 0.1971001 | 0.8458120 | -0.3473483 | 1.6581240 | 2.7609907
signed_bracket_an | 0.2678285 | 0.0700404 | 0.1987627 | 0.7941235 | -0.4692558 | 1.6500299 | 2.7528966
force | 0.2679410 | 0.0700570 | 0.1701110 | 0.7702971 | -0.5637519 | 1.5374581 | 2.6403248
pfn_an | 0.2680776 | 0.0700183 | 0.2370823 | 0.6641444 | -0.7585252 | 1.4008849 | 2.5037517
ot_an | 0.2681974 | 0.0700962 | 0.1022486 | 0.8206851 | -0.4207392 | 1.2811219 | 2.3839887
rocket_ridge | 0.2690218 | 0.0701911 | -0.0619268 | 0.3487008 | -1.6045990 | 0.4566721 | 1.5595389
pfn_base | 0.2693511 | 0.0702429 | -0.1515890 | -0.4119393 | -3.5724266 | 0.1273727 | 1.2302394
mean | 0.2694785 | 0.0702645 | -0.1888877 | -2.2400791 | -8.1435490 | 0.0000000 | 1.1028667
bayes_intercept | 0.2695709 | 0.0702714 | -0.2008294 | -2.8138735 | -9.7716462 | -0.0923746 | 1.0104921
signed_bracket_only | 0.2696005 | 0.0702803 | -0.2162045 | -2.0569230 | -7.7021874 | -0.1220404 | 0.9808263
levy_only | 0.2696055 | 0.0702810 | -0.2174733 | -2.0392972 | -7.6569206 | -0.1270361 | 0.9758307
logsig_an | 0.2697474 | 0.0702849 | -0.2243245 | 0.3694985 | -1.5215700 | -0.2689488 | 0.8339179
pfn_rocket | 0.2699980 | 0.0703194 | -0.2839508 | -0.2766417 | -3.2362058 | -0.5194777 | 0.5833890
levy | 0.2703098 | 0.0703990 | -0.4217319 | -0.3810951 | -3.4656388 | -0.8313502 | 0.2715166
signed_bracket | 0.2703138 | 0.0703997 | -0.4228017 | -0.3854062 | -3.4767734 | -0.8353613 | 0.2675055
controls | 0.2705813 | 0.0704623 | -0.5311564 | -0.3001801 | -3.2563302 | -1.1028667 | 0.0000000
ot | 0.2707007 | 0.0704782 | -0.5587241 | -0.3506934 | -3.3852675 | -1.2221998 | -0.1193331
logsig_only | 0.2709799 | 0.0704539 | -0.5166804 | -1.3548098 | -6.0045795 | -1.5014102 | -0.3985435
logsig | 0.2711986 | 0.0704939 | -0.5858094 | -0.7608903 | -4.4671111 | -1.7201226 | -0.6172559
bayes_base | 0.2728388 | 0.0707886 | -1.0957702 | -0.3139059 | -3.3091995 | -3.3602785 | -2.2574118

The unit of ΔLL is milli-nats per snap. The mean uses training rates. Controls are nested ridge logistic regression. The suffix an denotes phone-booth turning acceleration. The suffix only omits base controls. The model names pfn and pfn_rocket denote TabPFN v2 and TabPFN v2 on training-fold MiniROCKET components. The latter is a combined benchmark. No separately pretrained RocketPFN checkpoint was used.

## Full-cohort Bayesian diagnostics

Model | PSIS ELPD | Max Pareto k | WAIC ELPD | WAIC warning | Max R-hat | Min bulk ESS | Min tail ESS | Divergences
--- | --- | --- | --- | --- | --- | --- | --- | ---
intercept | -77.5726080 | 0.3891463 | -77.5469789 | True | 1.0029471 | 3208.3168319 | 1891.0826778 | 0
base | -80.2572211 | 0.8342133 | -79.2965391 | True | 1.0037480 | 1369.7580661 | 1114.2902566 | 0
an | -72.5421879 | 0.6973474 | -72.0629434 | True | 1.0030212 | 1979.2501611 | 1588.3995746 | 0
force | -74.2409126 | 0.7178309 | -73.6066707 | True | 1.0034258 | 1824.0332737 | 1689.0966672 | 0

## Survival and clock sensitivity

Cohort | Added signal | Events | C-index | Partial LL | Δ partial LL | HR | 95% low | 95% high | Bin NLL | Δ milli-nats/bin
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
all | context | 540 | 0.5620969 | -3420.3497632 | — | — | — | — | 0.0273041 | —
all | an | 540 | 0.6158055 | -3405.7348871 | 14.6148761 | 1.2447725 | 1.0867892 | 1.4257215 | 0.0271528 | 0.1513221
all | force | 540 | 0.6059475 | -3409.0048702 | 11.3448930 | 1.2398663 | 1.0760280 | 1.4286509 | 0.0271876 | 0.1164315
rookie | context | 252 | 0.5723090 | -1412.3568727 | — | — | — | — | 0.0246503 | —
rookie | an | 252 | 0.6017072 | -1404.5451782 | 7.8116944 | 1.2144934 | 1.0358058 | 1.4240066 | 0.0245689 | 0.0814331
rookie | force | 252 | 0.6024059 | -1405.2164400 | 7.1404326 | 1.2230316 | 1.0314614 | 1.4501815 | 0.0245984 | 0.0519601
strict_stop | context | 511 | 0.5527375 | -3242.9285159 | — | — | — | — | 0.0262517 | —
strict_stop | an | 511 | 0.6137043 | -3230.0722906 | 12.8562253 | 1.2572548 | 1.0963365 | 1.4417923 | 0.0260887 | 0.1629964
strict_stop | force | 511 | 0.6012617 | -3232.5886674 | 10.3398485 | 1.2535318 | 1.0907278 | 1.4406362 | 0.0261248 | 0.1269735
strict_4s | context | 435 | 0.5498009 | -3067.4491103 | — | — | — | — | 0.0262517 | —
strict_4s | an | 435 | 0.5952191 | -3047.1188818 | 20.3302284 | 1.2909655 | 1.1143082 | 1.4956292 | 0.0260887 | 0.1629964
strict_4s | force | 435 | 0.5852106 | -3051.5562751 | 15.8928352 | 1.2748373 | 1.0981416 | 1.4799640 | 0.0261248 | 0.1269735

## Rookie rates before 3.6 seconds

Player model | NLL | Brier | Weighted R² | Slope | Intercept | ΔLL vs mean | ΔLL vs controls
--- | --- | --- | --- | --- | --- | --- | ---
mean | 0.1946694 | 0.0459905 | -0.2721324 | -1.7048407 | -8.0123049 | 0.0000000 | 0.4414597
controls | 0.1951109 | 0.0460809 | -0.4260127 | -0.2848647 | -3.8207448 | -0.4414597 | 0.0000000
an | 0.1941298 | 0.0459534 | -0.2088752 | -0.1045926 | -3.2962310 | 0.5395587 | 0.9810184
force | 0.1941753 | 0.0459591 | -0.2185523 | -0.2896280 | -3.8437267 | 0.4941158 | 0.9355755
context hazard | 0.1955418 | 0.0460816 | -0.4272825 | -0.4159779 | -4.2068531 | -0.8723988 | -0.4309391
context binary_context | 0.1950012 | 0.0460325 | -0.3436542 | -0.2290832 | -3.6613140 | -0.3318158 | 0.1096439
an hazard | 0.1947475 | 0.0459951 | -0.2799881 | -0.2992615 | -3.8701107 | -0.0781400 | 0.3633197
an binary_context | 0.1940308 | 0.0459260 | -0.1622872 | 0.0244525 | -2.9113296 | 0.6385552 | 1.0800149
force hazard | 0.1950002 | 0.0460207 | -0.3235488 | -0.3590411 | -4.0453665 | -0.3308067 | 0.1106530
force binary_context | 0.1942656 | 0.0459523 | -0.2071063 | -0.0589379 | -3.1590131 | 0.4038449 | 0.8453046

## Frame prediction

Model | NLL | Brier | AUROC | Average precision | Slope | Intercept | Δ milli-nats/frame vs time
--- | --- | --- | --- | --- | --- | --- | ---
time | 0.0057177 | 0.0008184 | 0.8866495 | 0.0042575 | 1.0958197 | 0.4695996 | 0.0000000
lightgbm | 0.0044209 | 0.0007997 | 0.9691619 | 0.0519580 | 0.9153367 | -0.2130186 | 1.2968287
transformer | 0.0045268 | 0.0008131 | 0.9718272 | 0.0410440 | 0.7575545 | -0.9997969 | 1.1908737

## Combine acceleration and pre-event trajectories

Model | Window | Snaps | Players | xPressure ρ | Two-sided p | Δh ρ | Two-sided p
--- | --- | --- | --- | --- | --- | --- | ---
transformer | 0.5-1.0 | 7404 | 37 | 0.0448392 | 0.8051948 | -0.0406312 | 0.8281718
transformer | 1.0-1.5 | 7233 | 37 | -0.0296071 | 0.8941059 | 0.1458762 | 0.4635365
transformer | 1.5-2.0 | 6383 | 37 | -0.0183648 | 0.9200799 | 0.0355987 | 0.8501499
transformer | 2.0-2.5 | 4700 | 37 | -0.0135083 | 0.9480519 | -0.0106720 | 0.9530470
lightgbm | 0.5-1.0 | 7404 | 37 | 0.0094420 | 0.9570430 | 0.3191631 | 0.1008991
lightgbm | 1.0-1.5 | 7233 | 37 | 0.3179324 | 0.0849151 | 0.3237145 | 0.0819181
lightgbm | 1.5-2.0 | 6383 | 37 | 0.1737285 | 0.3536464 | -0.0561195 | 0.7732268
lightgbm | 2.0-2.5 | 4700 | 37 | 0.1809362 | 0.3476523 | 0.2720629 | 0.1818182

Snaps count all eligible windows before applying the player minimum of 20. Partial rank associations include class and the six player controls. P-values use 1,000 within-class permutations without multiplicity correction.
