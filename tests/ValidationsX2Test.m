classdef ValidationsX2Test < matlab.unittest.TestCase
    %VALIDATIONSX2TEST The X2 validation ports against NuGApy.
    %   Covers QuadraticSpacesWittAccuracyEvaluator and QuadraticSubspacesWittAccuracyEvaluator
    %   (with CrossWittSubspaceInputs). The data (tests/data_validations_x2.json) comes from
    %   tools/reference/gen_validations_x2.py.
    %
    %   The random streams of NumPy and MATLAB differ, so the benchmark values are not compared one
    %   to one. Both suites run the __main__ path (runCrossSpacesWitt / runCrossSubspacesWitt, i.e.
    %   runFullBenchmarks over dimensions 2..4, 5 trials, seed 42) and the test verifies, per
    %   configuration:
    %   - the same configurations (name, dimension, signature) in the same order;
    %   - the same row names in the same order (rows are matched by name);
    %   - every row that passes in Python passes in MATLAB;
    %   - the maximum errors of rows passing in both are of the same order: both are floored at
    %     ERROR_FLOOR and log10(MATLAB / Python) must not exceed MAX_LOG10_RATIO decades (the
    %     ratios are printed per suite); the index-defined rows (pure bit-mismatch counts) must be
    %     exactly 0 in MATLAB when they are 0 in Python. The ILL_CONDITIONED benchmarks are printed
    %     above the bound, not failed: the subspace invariants include getGapDistance, whose
    %     sqrt(1 - min(1, mc^2)) takes the square root of rounding noise when the smallest
    %     normalized cross-Gram singular value mc is 1 (two hyperplanes of an indefinite 4-space
    %     share a plane), so a draw gives 0 or ~1e-8 at random; NumPy shows 1e-8..1.2e-7 on
    %     other seeds of Witt(1,3) and Witt(3,1);
    %   - the printed CLI summary line.
    %   The deterministic helpers are compared on explicit inputs to ~1e-12 (relative, absolute
    %   below 1); error-sum helpers whose values are rounding noise are compared in absolute terms.
    %
    %   Run time: about 2 minutes.

    properties
        D       % decoded JSON
    end

    properties (Constant)
        Tol = 1e-12               % helpers: relative tolerance (absolute below 1)
        ERROR_FLOOR = 1e-15       % both maximum errors are floored here before the ratio
        MAX_LOG10_RATIO = 3       % "same order" bound for rows passing in both (MATLAB above Python)
        % Benchmarks whose maximum error is the square root of rounding noise on some draws (in
        % NumPy too): the ratio is printed, not checked (the pass implication still holds).
        ILL_CONDITIONED = {'Subspace Invariants, Distances & Angles'}
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.D = jsondecode(fileread(fullfile(here, 'data_validations_x2.json')));
        end
    end

    % ================================================================== suites
    methods (Test)
        function crossSpacesWitt(tc)
            ref = tc.D.spaces;
            t0 = tic;
            [txt, bad, evaluators] = ValidationsX2Test.runQuiet( ...
                @nuga.validations.QuadraticSpacesWittAccuracyEvaluator.runCrossSpacesWitt, ref);
            fprintf('  cross-spaces-witt: %d evaluators, %d failures, %.1f s (Python: %d failures)\n', ...
                numel(evaluators), bad, toc(t0), ref.bad);
            tc.compareSuite('cross-spaces-witt', ref, evaluators, txt, bad);
        end

        function crossSubspacesWitt(tc)
            ref = tc.D.subspaces;
            t0 = tic;
            [txt, bad, evaluators] = ValidationsX2Test.runQuiet( ...
                @nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.runCrossSubspacesWitt, ref);
            fprintf('  cross-subspaces-witt: %d evaluators, %d failures, %.1f s (Python: %d failures)\n', ...
                numel(evaluators), bad, toc(t0), ref.bad);
            tc.compareSuite('cross-subspaces-witt', ref, evaluators, txt, bad);
        end
    end

    % ================================================================== helpers: subspace module
    methods (Test)
        function subspaceModuleHelpers(tc)
            S = 'nuga.validations.QuadraticSubspacesWittAccuracyEvaluator';
            C = nuga.validations.CrossRepCommon;
            h = tc.D.helpers.subspaces;

            for k = 1:numel(h.coordinate_selector)
                r = h.coordinate_selector(k);
                tc.verifyEqual(feval([S '.coordinateSelector'], r.n, r.k, logical(r.zero_first)), ...
                    ValidationsX2Test.arr(r.m), sprintf('coordinateSelector(%d, %d, %d)', r.n, r.k, r.zero_first));
            end
            tc.compareConfigs(nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.getSpaces(2, 8), ...
                h.get_spaces, 'subspaces getSpaces(2, 8)');

            % CGA references on explicit canonical blades
            g = h.cga;
            mink = nuga.WittQuadraticSpace.minkowski(4).toCanonicalSpace();
            eucl = nuga.WittQuadraticSpace.euclidean(3).toCanonicalSpace();
            split = nuga.WittQuadraticSpace.witt(2, 2).toCanonicalSpace();
            v = mink.vector([0.3; -0.5; 0.7; 0.2], 'Weight', 1.7);
            plane = mink.subspace([1.0, 0.2; 0.0, 1.0; 0.5, -0.3; 0.25, 0.75], 0.9);
            ev = eucl.vector([0.3; -0.5; 0.7], 'Weight', 1.7);
            tc.near(feval([S '.cgaEoReference'], v), g.eo, 'cgaEoReference');
            tc.near(feval([S '.cgaEiReference'], v), g.ei, 'cgaEiReference');
            tc.near(v.getCgaVectorEoScalar(), g.eo_library, 'getCgaVectorEoScalar');
            tc.near(v.getCgaVectorEiScalar(), g.ei_library, 'getCgaVectorEiScalar');
            tc.verifyBlade(feval([S '.cgaMapReference'], plane), g.map_plane, 'cgaMapReference(plane)');
            tc.verifyBlade(plane.mapUsingCgaMusicalIsomorphism(), g.map_plane_library, 'mapUsingCgaMusicalIsomorphism');
            tc.near(feval([S '.cgaEoReference'], ev), g.eucl_eo, 'cgaEoReference (Euclidean)');
            tc.near(feval([S '.cgaEiReference'], ev), g.eucl_ei, 'cgaEiReference (Euclidean)');
            tc.verifyBlade(feval([S '.cgaMapReference'], ev), g.eucl_map, 'cgaMapReference (Euclidean)');
            splitVector = split.vector([1.0; 2.0; 3.0; 4.0]);
            tc.verifyEqual(ValidationsX2Test.errorText(@() feval([S '.cgaEoReference'], plane)), g.errors.eo_plane);
            tc.verifyEqual(ValidationsX2Test.errorText(@() feval([S '.cgaEiReference'], plane)), g.errors.ei_plane);
            tc.verifyEqual(ValidationsX2Test.errorText(@() feval([S '.cgaMapReference'], splitVector)), ...
                g.errors.map_split);
            tc.verifyEqual(ValidationsX2Test.errorText(@() feval([S '.requireMinkowski'], splitVector)), ...
                g.errors.require_split);
            tc.verifyEqual(ValidationsX2Test.errorText(@() feval([S '.requireMinkowski'], v)), g.errors.require_mink);

            w21 = nuga.WittQuadraticSpace.witt(2, 1);
            r = h.off_diagonal_gram_residual;
            tc.near(feval([S '.offDiagonalGramResidual'], w21, ValidationsX2Test.arr(r.basis)), r.value, ...
                'offDiagonalGramResidual');

            r = h.dual_blade;
            basis = ValidationsX2Test.arr(r.basis);
            tc.verifyBlade(feval([S '.dualBlade'], w21, r.weight, basis), r.blade, 'dualBlade');
            scalar = feval([S '.dualBlade'], w21, -1.25, zeros(3, 0));
            tc.near(scalar.Weight, r.scalar_weight, 'dualBlade (no columns)');
            tc.verifyEqual(scalar.SubspaceDimensions, 0, 'dualBlade (no columns): grade');
            tc.verifyBlade(feval([S '.hodgeDualBlade'], w21, w21.subspace(basis, 1.5)), r.hodge, 'hodgeDualBlade');

            r = h.transport;
            w22 = nuga.WittQuadraticSpace.witt(2, 2);
            source = w22.subspace(ValidationsX2Test.arr(r.q_basis), r.weight, true);
            frame = nuga.validations.CoordinateFrame(w22.getHadamardMatrix());
            moved = feval([S '.transport'], w22.toCanonicalSpace(), frame, source);
            tc.verifyClass(moved, 'nuga.CanonicalSubspace');
            tc.near(moved.getBasisMatrix(), r.basis, 'transport: basis');
            tc.verifyEqual(moved.Weight, r.moved_weight, 'transport: weight');
            movedScalar = feval([S '.transport'], w22.toSylvesterSpace(), C.IDENTITY_FRAME, w22.scalar(-0.75));
            tc.verifyClass(movedScalar, 'nuga.SylvesterSubspace');
            tc.verifyEqual(movedScalar.Weight, r.scalar_weight, 'transport: scalar weight');
            tc.verifyEqual(movedScalar.SubspaceDimensions, r.scalar_grade, 'transport: scalar grade');

            for k = 1:numel(h.list_bits)
                r = h.list_bits(k);
                tc.verifyEqual(feval([S '.listBits'], ValidationsX2Test.arr(r.x), ValidationsX2Test.arr(r.y), ...
                    @nuga.validations.CrossRepCommon.bitMismatches), r.value, sprintf('listBits #%d', k));
            end
            tc.verifyEqual(feval([S '.listBits'], {w21.scalar(1.0)}, {w21.scalar(1.0), w21.scalar(2.0)}, ...
                @nuga.validations.CrossRepCommon.rawSubspaceBitMismatches), 3.0, 'listBits (cells)');

            r = h.reversed;
            e = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator(w21, '', 1, 42);
            rev = e.reversedOrientation(w21.subspace(ValidationsX2Test.arr(r.basis_in), 0.8, true));
            tc.verifyEqual(rev.getBasisMatrix(), ValidationsX2Test.arr(r.basis), 'reversedOrientation: basis');
            tc.verifyEqual(rev.Weight, r.weight, 'reversedOrientation: weight');
            revScalar = e.reversedOrientation(w21.scalar(1.5));
            tc.verifyEqual(revScalar.Weight, r.scalar_weight, 'reversedOrientation: scalar');

            r = h.names;
            tc.verifyEqual(nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.fromDimensions(5, 1).SpaceName, ...
                r.from_dimensions_5);
            tc.verifyEqual(nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.fromSignature(1, 2, 1).SpaceName, ...
                r.from_signature_1_2);
            tc.verifyEqual(nuga.validations.QuadraticSubspacesWittAccuracyEvaluator(w22, '  ', 1).SpaceName, r.blank);
            tc.verifyEqual(nuga.validations.QuadraticSubspacesWittAccuracyEvaluator(w22, 'Split', 1).SpaceName, r.named);
            tc.verifyError(@() nuga.validations.QuadraticSubspacesWittAccuracyEvaluator([]), 'nuga:ValueError');

            % operator forms
            r = h.operators;
            x = w21.vector(ValidationsX2Test.arr(r.x), 'Weight', 1.0);
            y = w21.vector(ValidationsX2Test.arr(r.y), 'Weight', 0.5);
            vec = ValidationsX2Test.arr(r.v);
            sc = w21.scalar(2.0);
            cases = {'+x', {x}; '-x', {x}; 'x + y', {x, y}; 'x - y', {x, y}; 'x + v', {x, vec}; ...
                'v + x', {vec, x}; 'x - v', {x, vec}; 'v - x', {vec, x}; 's * x', {1.5, x}; 'x * s', {x, 1.5}; ...
                'x / s', {x, 4.0}; 'x + s', {sc, 0.5}; 's + x', {0.5, sc}; 'x - s', {sc, 0.5}; 's - x', {0.5, sc}};
            keys = {r.results.key};
            tc.verifyEqual(sort(keys(:)), sort(cases(:, 1)), 'operator keys (Python)');
            for k = 1:size(cases, 1)
                expected = r.results(strcmp(keys, cases{k, 1})).blade;
                tc.verifyBlade(feval([S '.applyOperator'], cases{k, 1}, cases{k, 2}{:}), expected, ...
                    sprintf('operator %s', cases{k, 1}));
            end
            table = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.operators();
            tableKeys = table.keys();
            tc.verifyEqual(sort(tableKeys(:)), sort(cases(:, 1)), 'operator table keys');

            % CrossWittSubspaceInputs keeps the fields in the dataclass order
            in = nuga.validations.CrossWittSubspaceInputs(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17);
            tc.verifyEqual(cellfun(@(p) in.(p), properties(in))', 1:17, 'CrossWittSubspaceInputs fields');
        end
    end

    % ================================================================== helpers: space module
    methods (Test)
        function spaceModuleHelpers(tc)
            P = 'nuga.validations.QuadraticSpacesWittAccuracyEvaluator';
            C = nuga.validations.CrossRepCommon;
            h = tc.D.helpers.spaces;

            for k = 1:numel(h.det_parts)
                r = h.det_parts(k);
                [a, b, c] = feval([P '.detParts'], ValidationsX2Test.arr(r.data));
                tc.verifyEqual([a; b; c], ValidationsX2Test.arr(r.parts), sprintf('detParts #%d', k));
            end
            tc.compareConfigs(nuga.validations.QuadraticSpacesWittAccuracyEvaluator.getSpaces(2, 8), h.get_spaces, ...
                'spaces getSpaces(2, 8)');

            w = nuga.WittQuadraticSpace.witt(2, 2);
            e = nuga.validations.QuadraticSpacesWittAccuracyEvaluator(w, '', 1, 42);
            r = h.reflections;
            normals = ValidationsX2Test.arr(r.normals);
            m = ValidationsX2Test.arr(r.m);
            tc.near(e.referenceMetricReflection(ValidationsX2Test.arr(r.normal)), r.reflection, ...
                'referenceMetricReflection');
            tc.near(e.referenceMetricReflectionProduct(normals), r.product, 'referenceMetricReflectionProduct');
            tc.near(e.metricIsometryResidual(m), r.isometry_residual, 'metricIsometryResidual');
            tc.verifyLessThan(abs(e.metricIsometryResidual(e.referenceMetricReflectionProduct(normals)) ...
                - r.isometry_residual_product), 1e-14, 'metricIsometryResidual(product)');
            tc.verifyEqual(ValidationsX2Test.errorText(@() e.referenceMetricReflection( ...
                ValidationsX2Test.arr(r.null_normal))), r.null_error, 'referenceMetricReflection(null normal)');

            % kernel errors on explicit inputs (rounding-level values: absolute comparison)
            r = h.kernel;
            u = ValidationsX2Test.arr(r.u);
            v = ValidationsX2Test.arr(r.v);
            b = ValidationsX2Test.arr(r.b);
            cf = e.CanonicalFrame;
            metricC = e.CanonicalSpace.getMetricMatrix();
            tc.small(feval([P '.kernelArithmeticError'], w, e.WittMetric, u, v, b), r.witt, 'kernelArithmeticError (Witt)');
            tc.small(feval([P '.kernelArithmeticError'], e.CanonicalSpace, metricC, cf.fromWitt(u), cf.fromWitt(v), ...
                cf.columnsFromWitt(b)), r.canonical, 'kernelArithmeticError (Canonical)');
            tc.small(e.kernelTransportError(metricC, cf.fromWitt(u), cf.fromWitt(v), u, v), r.transport, ...
                'kernelTransportError');

            r = h.representation;
            tc.small(e.representationMetricDataErrors('Canonical'), r.canonical, 'representationMetricDataErrors(Canonical)');
            tc.small(e.representationMetricDataErrors('Sylvester'), r.sylvester, 'representationMetricDataErrors(Sylvester)');
            tc.verifyEqual(ValidationsX2Test.errorType(@() e.representationMetricDataErrors('Witt')), r.unknown);
            tc.verifyEqual(e.basisSubspacesCatalogErrors(e.CanonicalSpace), h.catalog.canonical, 'catalog (Canonical)');
            tc.verifyEqual(e.basisSubspacesCatalogErrors(e.SylvesterSpace), h.catalog.sylvester, 'catalog (Sylvester)');
            tc.verifyEqual(feval([P '.accepts'], w, b, b), h.accepts.same, 'accepts (same)');
            tc.verifyEqual(feval([P '.accepts'], w, b, b(:, 1:2)), h.accepts.mismatched, 'accepts (mismatched)');
            tc.verifyEqual(feval([P '.accepts'], w, b(1:3, :), b(1:3, :)), h.accepts.rows, 'accepts (rows)');

            % subspace construction on explicit inputs: totals, bits and the breakdown
            r = h.construction;
            x = struct('Weight', r.x.weight, 'Vector', ValidationsX2Test.arr(r.x.vector), ...
                'SecondVector', ValidationsX2Test.arr(r.x.second_vector), 'Normal', ValidationsX2Test.arr(r.x.normal), ...
                'VectorArray', ValidationsX2Test.arr(r.x.vector_array), 'ShortArray', ValidationsX2Test.arr(r.x.short_array), ...
                'Basis', ValidationsX2Test.arr(r.x.basis), 'OrthonormalBasis', ValidationsX2Test.arr(r.x.orthonormal_basis), ...
                'PlaneSkew', ValidationsX2Test.arr(r.x.plane_skew));
            labels = {'canonical', 'sylvester'};
            spaces = {e.CanonicalSpace, e.SylvesterSpace};
            frames = {e.CanonicalFrame, e.IdentityFrame};
            for k = 1:2
                expected = r.(labels{k});
                list = feval([P '.entryList']);
                [mm, bits] = e.subspaceConstructionErrors(spaces{k}, frames{k}, x, list);
                cells = feval([P '.entryCells'], list);
                tc.small(mm, expected.mismatch, sprintf('subspaceConstructionErrors (%s): mismatch', labels{k}));
                tc.verifyEqual(bits, expected.bits, sprintf('subspaceConstructionErrors (%s): bits', labels{k}));
                tc.verifyEqual(cells(:, 1), expected.checks, sprintf('subspaceConstructionErrors (%s): checks', labels{k}));
                tc.verifyLessThan(max(abs(cell2mat(cells(:, 2)) - ValidationsX2Test.arr(expected.values))), 1e-13, ...
                    sprintf('subspaceConstructionErrors (%s): values', labels{k}));
                [mm2, bits2] = e.subspaceConstructionErrors(spaces{k}, frames{k}, x, []);
                tc.verifyEqual([mm2, bits2], [mm, bits], 'subspaceConstructionErrors without breakdown');
            end

            r = h.dictionary;
            basis = ValidationsX2Test.arr(r.basis);
            tc.small(e.subspaceFromDictionaryErrors(e.CanonicalSpace, e.CanonicalFrame, basis, r.grade, r.weight), ...
                r.canonical, 'subspaceFromDictionaryErrors (Canonical)');
            tc.small(e.subspaceFromDictionaryErrors(e.SylvesterSpace, e.IdentityFrame, basis, r.grade, r.weight), ...
                r.sylvester, 'subspaceFromDictionaryErrors (Sylvester)');
            tc.small(e.subspaceFromDictionaryErrors(e.CanonicalSpace, e.CanonicalFrame, zeros(4, 0), 0, 0.75), ...
                r.canonical_scalar, 'subspaceFromDictionaryErrors (scalar)');

            r = h.bivector;
            coefficients = ValidationsX2Test.arr(r.coefficients);
            generator = coefficients * e.WittMetric;
            xb = struct('Coefficients', coefficients, 'Generator', generator, 'Rotor', C.referenceExp(0.5 * generator), ...
                'U', ValidationsX2Test.arr(r.u), 'V', ValidationsX2Test.arr(r.v), 'PlaneWeight', r.plane_weight);
            tc.small(e.bivectorConstructionErrors(e.CanonicalSpace, e.CanonicalFrame, xb), r.canonical, ...
                'bivectorConstructionErrors (Canonical)');
            tc.small(e.bivectorConstructionErrors(e.SylvesterSpace, e.IdentityFrame, xb), r.sylvester, ...
                'bivectorConstructionErrors (Sylvester)');

            r = h.similitude;
            a2 = [0.6; 0.8; 0.0; 0.0];
            b2 = [0.0; 0.0; 0.6; 0.8];
            xs = struct('Scale', r.scale, 'PlaneWeight', r.plane_weight, 'U', xb.U, 'V', xb.V, ...
                'Generator', 0.5 * generator, 'PlaneSkew', 0.4 * (a2 * b2.' - b2 * a2.'), ...
                'Normals', ValidationsX2Test.arr(r.normals), 'Rotor', C.referenceExp(0.5 * generator), ...
                'Improper', e.referenceMetricReflectionProduct(normals));
            tc.small(e.similitudeConstructionErrors(e.CanonicalSpace, e.CanonicalFrame, xs), r.canonical, ...
                'similitudeConstructionErrors (Canonical)');
            tc.small(e.similitudeConstructionErrors(e.SylvesterSpace, e.IdentityFrame, xs), r.sylvester, ...
                'similitudeConstructionErrors (Sylvester)');

            r = h.eigenspaces;
            tc.small(e.eigenspaceErrors(e.CanonicalSpace, e.CanonicalFrame, m), r.canonical, 'eigenspaceErrors (Canonical)');
            tc.small(e.eigenspaceErrors(e.SylvesterSpace, e.IdentityFrame, m), r.sylvester, 'eigenspaceErrors (Sylvester)');

            r = h.text;
            tv = ValidationsX2Test.arr(r.v);
            tc.verifyEqual(e.coordinateTransformTextErrors(e.CanonicalSpace, tv), r.canonical, 'text errors (Canonical)');
            tc.verifyEqual(e.coordinateTransformTextErrors(e.SylvesterSpace, tv), r.sylvester, 'text errors (Sylvester)');
            tc.verifyEqual(w.toGaText(tv), r.witt_text, 'Witt toGaText');
            tc.verifyEqual(e.CanonicalSpace.toGaText(tv), r.canonical_text, 'Canonical toGaText');

            % the layout block. NuGApy compares a rounded product bit by bit here and flags it; the port
            % compares the canonical spaces, as NuGA.NET does, and prints one line without a flag.
            r = h.layout;
            [out, sink] = ValidationsX2Test.collector();
            e.Out = out;
            e.printWittLayoutErrors();
            lines = sink.values()';
            tc.verifyEqual(numel(lines), 2, 'layout lines');
            tc.verifyEmpty(strfind(lines{1}, 'display tolerance'), 'layout lines');
            tc.verifyEqual(e.Results{end}.Name, r.name, 'layout result name');
            tc.verifyLessThan(e.Results{end}.MaxError, 1e-14, 'layout value');
        end
    end

    % ================================================================== comparison
    methods (Access = private)
        function compareSuite(tc, tag, ref, evaluators, txt, bad)
            % Configurations, rows, pass implication, ratios and the CLI line of one suite.
            py = ref.evaluators;
            tc.verifyEqual(numel(evaluators), numel(py), sprintf('%s: evaluator count', tag));
            n = min(numel(evaluators), numel(py));
            allPy = cell(0, 4);
            allMl = cell(0, 4);
            exact = false(0, 1);
            for k = 1:n
                e = evaluators{k};
                p = py(k);
                label = sprintf('%s %s (dim %d)', tag, p.name, p.dims);
                tc.verifyEqual(e.SpaceName, p.name, sprintf('%s: name', label));
                tc.verifyEqual([e.Dimensions, e.WittSpace.PositiveDimensions, e.WittSpace.NegativeDimensions], ...
                    [p.dims, p.p, p.q], sprintf('%s: dimensions and signature', label));
                pyRows = ValidationsX2Test.pyRows(p.rows);
                mlRows = ValidationsX2Test.resultRows(e.Results);
                tc.verifyEqual(mlRows(:, 1), pyRows(:, 1), sprintf('%s: row names in order', label));
                % match by name (names are unique within an evaluator)
                [found, at] = ismember(pyRows(:, 1), mlRows(:, 1));
                tc.verifyTrue(all(found), sprintf('%s: rows missing in MATLAB: %s', label, ...
                    strjoin(pyRows(~found, 1), '; ')));
                pyRows = pyRows(found, :);
                mlRows = mlRows(at(found), :);
                lost = {};
                for r = 1:size(pyRows, 1)
                    if pyRows{r, 4} && ~mlRows{r, 4}
                        lost{end + 1} = sprintf('%s: Python %.3g, MATLAB %.3g', mlRows{r, 1}, pyRows{r, 2}, ...
                            mlRows{r, 2}); %#ok<AGROW>
                    end
                end
                tc.verifyEmpty(lost, sprintf('%s: rows passing in Python and failing in MATLAB:\n%s', label, ...
                    strjoin(lost, newline)));
                tc.verifyLessThanOrEqual(numel(e.failures()), p.failures, sprintf('%s: failures', label));
                allPy = [allPy; pyRows]; %#ok<AGROW>
                allMl = [allMl; mlRows]; %#ok<AGROW>
                exact = [exact; ValidationsX2Test.isExactRow(pyRows(:, 1))]; %#ok<AGROW>
            end
            % index-defined (bit-count) rows: exactly 0 in MATLAB when 0 in Python
            zeroPy = exact & cellfun(@(v) v == 0, allPy(:, 2));
            nonzero = zeroPy & cellfun(@(v) v ~= 0, allMl(:, 2));
            tc.verifyFalse(any(nonzero), sprintf('%s: bit-count rows nonzero in MATLAB: %s', tag, ...
                strjoin(unique(allMl(nonzero, 1)), '; ')));
            ratios = ValidationsX2Test.printRatios(tag, allPy, allMl);
            illConditioned = startsWith(allMl(:, 1), ValidationsX2Test.ILL_CONDITIONED);
            for k = find(ratios > ValidationsX2Test.MAX_LOG10_RATIO & illConditioned)'
                fprintf('    (ill-conditioned benchmark, ratio not checked: %s: MATLAB %.3g, Python %.3g)\n', ...
                    allMl{k, 1}, allMl{k, 2}, allPy{k, 2});
            end
            far = find(ratios > ValidationsX2Test.MAX_LOG10_RATIO & ~illConditioned);
            tc.verifyEmpty(far, sprintf('%s: MATLAB maximum errors more than %d decades above Python: %s', tag, ...
                ValidationsX2Test.MAX_LOG10_RATIO, strjoin(allMl(far, 1), '; ')));
            for k = find(ratios < -ValidationsX2Test.MAX_LOG10_RATIO)'
                fprintf('    (MATLAB much smaller than Python: %s: MATLAB %.3g, Python %.3g)\n', allMl{k, 1}, ...
                    allMl{k, 2}, allPy{k, 2});
            end
            % the CLI summary line
            lines = strsplit(strtrim(txt), newline);
            tc.verifyEqual(lines{end}, sprintf('%s: %d unexpected failures', tag, bad), sprintf('%s: CLI line', tag));
            tc.verifyLessThanOrEqual(bad, ref.bad, sprintf('%s: CLI failure count', tag));
        end

        function compareConfigs(tc, configs, ref, label)
            tc.verifyEqual(numel(configs), numel(ref), [label ': count']);
            for k = 1:min(numel(configs), numel(ref))
                tc.verifyEqual(configs(k).Name, ref(k).name, sprintf('%s #%d: name', label, k));
                tc.verifyEqual([configs(k).Space.PositiveDimensions, configs(k).Space.NegativeDimensions], ...
                    [ref(k).p, ref(k).q], sprintf('%s #%d: signature', label, k));
            end
        end

        function verifyBlade(tc, s, expected, label)
            % Weight, grade and Plucker coordinates of a blade.
            tc.verifyEqual(s.SubspaceDimensions, expected.grade, [label ': grade']);
            tc.near(s.Weight, expected.weight, [label ': weight']);
            tc.near(nuga.validations.CrossRepCommon.pluckerCoordinates(s.getBasisMatrix(), s.Weight), ...
                expected.plucker, [label ': Plucker coordinates']);
        end

        function near(tc, actual, expected, label)
            actual = double(actual);
            expected = ValidationsX2Test.arr(expected);
            if isvector(actual) && isvector(expected)
                actual = actual(:);
                expected = expected(:);
            end
            tc.verifyEqual(size(actual), size(expected), [label ': size']);
            if ~isequal(size(actual), size(expected))
                return;
            end
            same = (isnan(actual) & isnan(expected)) | (actual == expected);
            err = abs(actual - expected) ./ max(1, abs(expected));
            err(same) = 0;
            tc.verifyLessThanOrEqual(max([err(:); 0]), ValidationsX2Test.Tol, label);
        end

        function small(tc, actual, expected, label)
            % Error sums at rounding level: both below 1e-12 and equal to 1e-12 in absolute terms.
            expected = ValidationsX2Test.arr(expected);
            tc.verifyLessThanOrEqual(abs(actual - expected), ValidationsX2Test.Tol, label);
            tc.verifyLessThanOrEqual(abs(actual), 1e-12, [label ': rounding level']);
        end
    end

    methods (Static, Access = private)
        function [txt, bad, evaluators] = runQuiet(entry, ref) %#ok<INUSD> (used inside evalc)
            % Run a CLI entry point with the reference settings, capturing its console report.
            bad = [];
            evaluators = [];
            txt = evalc('[bad, evaluators] = entry(ref.min, ref.max, ref.trials, ref.seed);');
        end

        function tf = isExactRow(names)
            % Index-defined rows whose value is a pure count of bit mismatches.
            tf = contains(names, 'bit mismatches') & ~contains(names, 'deviations');
        end

        function ratios = printRatios(tag, py, ml)
            % log10(MATLAB / Python) of the floored maximum errors of the rows passing in both.
            ratios = zeros(size(py, 1), 1);
            used = false(size(py, 1), 1);
            fl = ValidationsX2Test.ERROR_FLOOR;
            for k = 1:size(py, 1)
                p = py{k, 2};
                m = ml{k, 2};
                if py{k, 4} && ml{k, 4} && isfinite(p) && isfinite(m)
                    used(k) = true;
                    ratios(k) = log10(max(abs(m), fl) / max(abs(p), fl));
                end
            end
            if any(used)
                [~, worst] = max(abs(ratios));
                fprintf(['  %s: %d rows, log10(MATLAB/Python max error): median %+.2f, mean |.| %.2f, ' ...
                    'max |.| %.2f (%s: MATLAB %.3g, Python %.3g)\n'], tag, nnz(used), median(ratios(used)), ...
                    mean(abs(ratios(used))), abs(ratios(worst)), py{worst, 1}, ml{worst, 2}, py{worst, 2});
            end
        end

        function rows = pyRows(s)
            % JSON rows (struct array name/max/tol/passed) as an n x 4 cell.
            rows = cell(numel(s), 4);
            for k = 1:numel(s)
                rows(k, :) = {s(k).name, ValidationsX2Test.arr(s(k).max), ValidationsX2Test.arr(s(k).tol), ...
                    logical(s(k).passed)};
            end
        end

        function rows = resultRows(results)
            % A cell of BenchmarkResult as an n x 4 cell {name, max, tol, passed}.
            rows = cell(numel(results), 4);
            for k = 1:numel(results)
                r = results{k};
                rows(k, :) = {r.Name, r.MaxError, r.DisplayTolerance, logical(r.Passed)};
            end
        end

        function s = errorText(fn)
            % '' when fn succeeds, otherwise Python's "TypeName: message".
            s = '';
            try
                nuga.validations.CrossRepCommon.callForValue(fn);
            catch ME
                s = sprintf('%s: %s', nuga.validations.CrossRepCommon.exceptionTypeName(ME), ME.message);
            end
        end

        function s = errorType(fn)
            % '' when fn succeeds, otherwise Python's exception type name.
            s = '';
            try
                nuga.validations.CrossRepCommon.callForValue(fn);
            catch ME
                s = nuga.validations.CrossRepCommon.exceptionTypeName(ME);
            end
        end

        function v = arr(x)
            % JSON value -> double: "NaN"/"Infinity"/"-Infinity" strings, nested cells of rows.
            if isnumeric(x) || islogical(x)
                v = double(x);
            elseif ischar(x)
                switch x
                    case 'NaN', v = NaN;
                    case 'Infinity', v = Inf;
                    case '-Infinity', v = -Inf;
                    otherwise, error('ValidationsX2Test:json', 'Unexpected JSON string %s', x);
                end
            elseif iscell(x)
                parts = cellfun(@ValidationsX2Test.arr, x, 'UniformOutput', false);
                if all(cellfun(@isscalar, parts))
                    v = reshape(cell2mat(parts), [], 1);
                else
                    v = cell2mat(cellfun(@(p) reshape(p, 1, []), parts(:), 'UniformOutput', false));
                end
            else
                error('ValidationsX2Test:json', 'Unexpected JSON value of class %s', class(x));
            end
        end

        function [out, sink] = collector()
            % out(line) appends line to sink (a containers.Map index -> line).
            sink = containers.Map('KeyType', 'double', 'ValueType', 'any');
            out = @(line) ValidationsX2Test.appendLine(sink, line);
        end

        function appendLine(sink, line)
            sink(sink.Count + 1) = line; %#ok<NASGU> (a handle: containers.Map)
        end
    end
end
