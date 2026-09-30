% Exercise 3.3: small-load bending test of a slender truss beam.
% Assumed consistent units: length 20, height 1, E=1, member area A=1.
% 20 square panels; 42 nodes; 101 truss elements.
% Bottom/top node pairs run left to right: (1,2), (3,4), ..., (41,42).
% Both left-end nodes are fixed in x and y.
% Crossed diagonals have NO nodes at their intersections.
% Downward tip force 1e-6 at node 41; Pfinal is a load multiplier.
% For this test set the additional spring stiffness k=0 in the solver.
% The two-bar analytical plot is not applicable to this beam.

X = [
0 0
0 1
1 0
1 1
2 0
2 1
3 0
3 1
4 0
4 1
5 0
5 1
6 0
6 1
7 0
7 1
8 0
8 1
9 0
9 1
10 0
10 1
11 0
11 1
12 0
12 1
13 0
13 1
14 0
14 1
15 0
15 1
16 0
16 1
17 0
17 1
18 0
18 1
19 0
19 1
20 0
20 1
];

IX = [
1 2 1
3 4 1
5 6 1
7 8 1
9 10 1
11 12 1
13 14 1
15 16 1
17 18 1
19 20 1
21 22 1
23 24 1
25 26 1
27 28 1
29 30 1
31 32 1
33 34 1
35 36 1
37 38 1
39 40 1
41 42 1
1 3 1
2 4 1
1 4 1
2 3 1
3 5 1
4 6 1
3 6 1
4 5 1
5 7 1
6 8 1
5 8 1
6 7 1
7 9 1
8 10 1
7 10 1
8 9 1
9 11 1
10 12 1
9 12 1
10 11 1
11 13 1
12 14 1
11 14 1
12 13 1
13 15 1
14 16 1
13 16 1
14 15 1
15 17 1
16 18 1
15 18 1
16 17 1
17 19 1
18 20 1
17 20 1
18 19 1
19 21 1
20 22 1
19 22 1
20 21 1
21 23 1
22 24 1
21 24 1
22 23 1
23 25 1
24 26 1
23 26 1
24 25 1
25 27 1
26 28 1
25 28 1
26 27 1
27 29 1
28 30 1
27 30 1
28 29 1
29 31 1
30 32 1
29 32 1
30 31 1
31 33 1
32 34 1
31 34 1
32 33 1
33 35 1
34 36 1
33 36 1
34 35 1
35 37 1
36 38 1
35 38 1
36 37 1
37 39 1
38 40 1
37 40 1
38 39 1
39 41 1
40 42 1
39 42 1
40 41 1
];

mprop = [
1 1
];

bound = [
1 1 0
1 2 0
2 1 0
2 2 0
];

loads = [
41 1 -0.002002
42 1 -0.001998
];

Pfinal = 1;
nincr = 100;
plotdof = 82;
imax = 100;
eps_stop = 1e-8;
