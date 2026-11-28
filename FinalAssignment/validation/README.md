# Validation tests (Nick's part: Q4 baseline, Q6, static condensation, QM6, convergence, realistic examples)

Open `Validation-tests-explained.html` first. It explains every test: the question,
why it was chosen, what we expected, the result and what it means.

    plots/      every figure as .png (viewing) and .pdf (report)
    results/    summary.json with every number used on the page
    tools/      the scripts that produce everything

## Rerunning

The scripts drive the course program through a slightly extended main program,
`tools/pointstress.f90`, which runs the normal solver and afterwards writes the stress at
5 x 5 points in every element. No course file is changed. From `validation/tools`:

    F=../..   # the FinalAssignment folder
    gfortran -O2 -ffree-line-length-none -o femval $F/types.f90 $F/fedata.f90 $F/numeth.f90 \
        $F/processor.f90 $F/link1.f90 $F/plane42.f90 $F/fea.f90 pointstress.f90
    gfortran -O2 -ffree-line-length-none -o ketool $F/types.f90 $F/fedata.f90 $F/numeth.f90 \
        $F/plane42.f90 ketool.f90
    gfortran -O2 -ffree-line-length-none -o ketool_pe $F/types.f90 $F/fedata.f90 $F/numeth.f90 \
        $F/plane42.f90 ketool_pe.f90
    # program as it was before step 3 (only used by tests_B.py, "Q6 before step 3")
    (cd nostep3 && gfortran -O2 -ffree-line-length-none -o ../femval_nostep3 $F/types.f90 $F/fedata.f90 \
        $F/numeth.f90 $F/processor.f90 $F/link1.f90 plane42.f90 $F/fea.f90 ../pointstress.f90)

    python3 tests_A.py   # locking, eigenmodes, independent check of condensation
    python3 tests_B.py   # stresses (step 3)
    python3 tests_C.py   # skewed elements, patch test map, gaps (step 4)
    python3 tests_D.py   # convergence studies (about 2 minutes)
    python3 tests_E.py   # realistic examples, convergence, rubber, round-off (about 4 minutes)
    python3 build_html.py

Needs Python 3 with numpy, scipy and matplotlib. Runs whose input file did not change are not repeated,
so rerunning a script after changing only a plot takes seconds. Input and output files of all runs are written to
`validation/runs` (created automatically, several thousand small files).

`tools/nostep3/plane42.f90` is a copy of plane42.f90 from before step 3. It is only there to show
what the stresses looked like without the bump strains.
