rows=120 complete problems=30 harness_errors=0
| arm | correct | mean tokens | median tokens | mean s | median s | total min |
|---|---|---|---|---|---|---|
| vanilla_b1 | 18/30 | 4796 | 6166 | 28.3 | 33.4 | 14.2 |
| long_b1 | 26/30 | 10658 | 11423 | 89.9 | 96.0 | 44.9 |
| maj4_prose | 23/30 | 16374 | 19584 | 47.7 | 57.7 | 23.9 |
| cortheon_full | 27/30 | 23892 | 12681 | 89.8 | 59.7 | 44.9 |
cortheon vs long_b1: fixes ['AIME25_09', 'AIME25_15', 'AIME25_28'] breaks ['AIME25_11', 'AIME25_13'] exact McNemar p=1.000
cortheon vs maj4_prose: fixes ['AIME25_09', 'AIME25_15', 'AIME25_23', 'AIME25_28'] breaks [] exact McNemar p=0.125
wrong answers:
  AIME25_02 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='228' expected='588')
  AIME25_07 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='479' expected='821')
  AIME25_09 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='196' expected='62'); long_b1(long_b1 | finish=stop | WRONG: got='105' expected='62' | err=); maj4_prose(maj4_prose (1/4; votes=[16:1]) | WRONG: got='16' expected='62')
  AIME25_11 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='36' expected='259'); maj4_prose(maj4_prose (1/4 (tie->low_temp); votes=[37:1, 2:1, 631:1, 65:1]) | WRONG: got='37' expected='259'); cortheon_full(pairwise_tiebreak_A | wave2=True | WRONG: got='137' expected='259')
  AIME25_13 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='E[I_3] = 90 + 25 * (2)/(3) + 15 * (1)/(3) + 15 * (2)/(3) + 15 * (1)/(3)); maj4_prose(maj4_prose (1/4 (tie->low_temp); votes=[196:1, 362:1, 204:1]) | WRONG: got='196' expected='204'); cortheon_full(pairwise_tiebreak_A | wave2=True | WRONG: got='387' expected='204')
  AIME25_14 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='55' expected='60'); long_b1(long_b1 | finish=length | WRONG: got='x: 65*195/(14*361) -21/2 = [65*195 -21*361]/(14*361)? 21/2 =21*361/(14*3); maj4_prose(maj4_prose (1/4 (tie->low_temp); votes=[57:1, 38:1, 47:1, 54:1]) | WRONG: got='57' expected='60'); cortheon_full(wave2_verified (0 PAL) | wave2=True | WRONG: got='63' expected='60')
  AIME25_15 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='220' expected='735'); long_b1(long_b1 | finish=stop | WRONG: got='384' expected='735' | err=); maj4_prose(maj4_prose (1/4 (tie->low_temp); votes=[37:1, 401:1, 441:1]) | WRONG: got='37' expected='735')
  AIME25_20 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='408' expected='336')
  AIME25_23 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='600' expected='610'); maj4_prose(maj4_prose (2/4; votes=[600:2, 800:1]) | WRONG: got='600' expected='610')
  AIME25_26 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='| 11 | 1 | 24 | ✓ | 2 | $2^1 = 2$ |' expected='113')
  AIME25_28 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='625' expected='248'); long_b1(long_b1 | finish=stop | WRONG: got='748' expected='248' | err=); maj4_prose(maj4_prose (1/4 (tie->low_temp); votes=[714:1, 999:1, 437:1, 36:1]) | WRONG: got='714' expected='248')
  AIME25_30 vanilla_b1(vanilla_b1 | finish=stop | WRONG: got='154' expected='240')
