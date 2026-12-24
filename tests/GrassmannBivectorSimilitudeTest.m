classdef GrassmannBivectorSimilitudeTest < matlab.unittest.TestCase
    %GRASSMANNBIVECTORSIMILITUDETEST nuga.GrassmannBivector, nuga.GrassmannSimilitude and
    %   nuga.PlaneExponential against NuGApy reference data
    %   (tools/reference/gen_grassmann_bivector_similitude.py), dimensions 2..7.
    %
    %   Non-unique results (plane bases, Schur bases, subspace bases) are compared through
    %   invariants: sorted plane weights, sums of Pluecker coordinates, projectors. Numbers
    %   agree to ~1e-12 relative; the coefficient arithmetic and the compensated kernels
    %   bit for bit. Tests that need nuga.GrassmannSpace are skipped (assumption failure)
    %   while that class does not exist.

    properties
        R
    end

    properties (TestParameter)
        n = {2, 3, 4, 5, 6, 7}
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.R = load(fullfile(here, 'data_grassmann_bivector_similitude.mat'));
        end
    end

    methods (Access = private)
        function v = ref(tc, n, name)
            v = tc.R.(sprintf('n%d_%s', n, name));
        end

        function close(tc, actual, expected, msg, rel)
            if nargin < 5
                rel = 1e-12;
            end
            tc.verifySize(actual, size(expected), msg);
            if ~isequal(size(actual), size(expected))
                return;
            end
            fin = isfinite(expected);
            tc.verifyEqual(actual(~fin), expected(~fin), msg);   % +-Inf, NaN exactly
            scale = max([1; abs(expected(fin))]);
            tc.verifyEqual(actual(fin), expected(fin), 'AbsTol', rel * scale, msg);
        end

        function sp = space(tc, n)
            tc.assumeTrue(exist('nuga.GrassmannSpace', 'class') == 8, 'nuga.GrassmannSpace is not available yet.');
            sp = nuga.GrassmannSpace.grassmann(n);
        end

        function needSubspace(tc)
            % the remaining checks of a test need nuga.GrassmannSubspace
            tc.assumeTrue(exist('nuga.GrassmannSubspace', 'class') == 8, 'nuga.GrassmannSubspace is not available yet.');
        end
    end

    methods (Static, Access = private)
        function p = pluecker(sub)
            % weighted Pluecker coordinates over the lexicographic k-subsets of rows
            q = sub.BasisMatrix;
            [n, k] = size(q);
            if k == 0
                p = sub.Weight;
                return;
            end
            rows = nchoosek(1:n, k);
            p = zeros(size(rows, 1), 1);
            for i = 1:size(rows, 1)
                p(i) = det(q(rows(i, :), :)) * sub.Weight;
            end
        end

        function s = plueckerSum(subs, len)
            s = zeros(len, 1);
            for i = 1:numel(subs)
                s = s + GrassmannBivectorSimilitudeTest.pluecker(subs{i});
            end
        end

        function k = angleKey(z)
            [~, k] = sortrows([round(angle(z(:)) * 1e8), round(abs(z(:)) * 1e8)]);
        end
    end

    methods (Test)
        % ------------------------------------------------ independent of GrassmannSpace

        function moduleHelpers(tc)
            r = tc.R;
            tc.verifyEqual(nuga.GrassmannBivector.toExactSkew(r.h_noisy), r.h_exactskew);
            tc.verifyEqual(nuga.GrassmannBivector.antisymmetricPartTimesTwo(r.h_x), r.h_anti2);
            for tag = {'p4', 'p6', 'p5'}
                t = tag{1};
                [s, la] = nuga.GrassmannBivector.pfaffianInternal(r.(['h_' t]), 0.0);
                tc.verifyEqual(s, r.(['h_' t '_sign']), ['pfaffian sign ' t]);
                tc.close(la, r.(['h_' t '_log']), ['pfaffian log ' t]);
            end
            % Pf^2 = det for a generic skew matrix
            [s, la] = nuga.GrassmannBivector.pfaffianInternal(r.h_p6);
            tc.verifyEqual((s * exp(la))^2, det(r.h_p6), 'RelTol', 1e-12);
            for tag = {'rd0', 'rdt'}
                t = tag{1};
                [s, la] = nuga.GrassmannBivector.pfaffianInternal(r.h_rd, r.(['h_' t '_thr']));
                tc.verifyEqual(s, r.(['h_' t '_sign']), ['pfaffian sign ' t]);
                tc.close(la, r.(['h_' t '_log']), ['pfaffian log ' t]);
            end
        end

        function probeSigns(tc)
            tc.verifyEqual(nuga.GrassmannBivector.seedProbeSigns(400), tc.R.h_probes);
            tc.verifyEqual(nuga.GrassmannBivector.seedProbeSigns(7), tc.R.h_probes(1:7));
        end

        function planeExponential(tc)
            r = tc.R;
            for i = 1:size(r.pe_in, 1)
                c = num2cell(r.pe_in(i, :));
                p = nuga.PlaneExponential.analyze(c{:});
                got = [double(p.Kind), p.N1u, p.N1v, p.N2u, p.N2v, p.F1, p.F2];
                tc.verifyEqual(got, r.pe_out(i, :), 'AbsTol', 1e-14 * max(1, max(abs(r.pe_out(i, :)))), sprintf('case %d', i));
                % repr text, from Python's own values (sin/cos/atan2 may differ in the last bit)
                v = num2cell(r.pe_out(i, :));
                tc.verifyEqual(nuga.PlaneExponential(v{:}).toString(), r.pe_repr{i}, sprintf('repr %d', i));
            end
            for i = 1:size(r.pe_err, 1)
                c = num2cell(r.pe_err(i, :));
                tc.verifyError(@() nuga.PlaneExponential.analyze(c{:}), 'nuga:ValueError');
            end
            p = nuga.PlaneExponential(nuga.PlaneExponentialKind.CLOSED_FORM, 'F1', 2, 'F2', 3);
            tc.verifyTrue(p == nuga.PlaneExponential(2, 0, 0, 0, 0, 2, 3));
            tc.verifyEqual(p.Kind, nuga.PlaneExponentialKind.CLOSED_FORM);
        end

        % --------------------------------------------------------------- bivectors

        function bivectorArithmetic(tc, n)
            sp = tc.space(n);
            b1 = sp.bivector(tc.ref(n, 'c1'));
            b2 = sp.bivector(tc.ref(n, 'c2'));
            tc.verifyEqual(b1.CoefficientsMatrix, tc.ref(n, 'b1c'));
            tc.verifyEqual(b1.GeneratorMatrix, tc.ref(n, 'b1c'));
            tc.verifyEqual(b1.Grade, 2);
            tc.verifyEqual(cm(b1 + b2), tc.ref(n, 'plus'));
            tc.verifyEqual(b1.add(b2).CoefficientsMatrix, tc.ref(n, 'plus'));
            tc.verifyEqual(cm(b1 - b2), tc.ref(n, 'minus'));
            tc.verifyEqual(b1.subtract(b2).CoefficientsMatrix, tc.ref(n, 'minus'));
            tc.verifyEqual(cm(b1 * 2.5), tc.ref(n, 'mul'));
            tc.verifyEqual(cm(-0.75 * b1), tc.ref(n, 'rmul'));
            tc.verifyEqual(cm(-0.75 .* b1), tc.ref(n, 'rmul'));
            tc.verifyEqual(cm(b1 / 3.0), tc.ref(n, 'div'));
            tc.verifyEqual(cm(b1 ./ 3.0), tc.ref(n, 'div'));
            tc.verifyEqual(cm(-b1), tc.ref(n, 'neg'));
            tc.verifyEqual(b1.scale(1.25).CoefficientsMatrix, tc.ref(n, 'scale'));
            tc.close(b1.normalize().CoefficientsMatrix, tc.ref(n, 'normalize'), 'normalize');
            tc.verifyEqual(b1.getIsometryGeneratorMatrix(), tc.ref(n, 'iso'));
            tc.verifyEqual(b1.get2formMatrix(), tc.ref(n, 'iso'));
            d = b1.getGaBasisScalarDictionary(2.0);
            tc.verifyEqual([d.Value].', tc.ref(n, 'dictv'));
            tc.verifyEqual(vertcat(d.Indices), nchoosek(1:n, 2));
            e = b1.enumerateIndexed();
            tc.verifyEqual(numel(e), n * (n - 1) / 2);
            tc.verifyEqual(tc.ref(n, 'repr'), b1.toString());
            tc.verifyError(@() b1.scale(Inf), 'nuga:ValueError');
            tc.verifyError(@() b1 * b2, 'nuga:TypeError');
            tc.verifyError(@() sp.bivector(ones(n)), 'nuga:ValueError');
        end

        function bivectorNormsAndPlanes(tc, n)
            sp = tc.space(n);
            b1 = sp.bivector(tc.ref(n, 'c1'));
            b2 = sp.bivector(tc.ref(n, 'c2'));
            bs = sp.bivector(tc.ref(n, 'cs'));
            tc.verifyEqual(b1.normSquared(), tc.ref(n, 'ns'));
            tc.close(b1.magnitude(), tc.ref(n, 'mag'), 'magnitude');
            tc.close(b1.quadBladeNormSquared(), tc.ref(n, 'qbn'), 'quadBladeNormSquared');
            tc.close(bs.quadBladeNormSquared(), tc.ref(n, 'qbns'), 'quadBladeNormSquared simple');
            tc.verifyEqual(b1.innerProduct(b2), tc.ref(n, 'ip'));
            tc.close(b1.grassmannDistanceTo(b2), tc.ref(n, 'gd'), 'grassmannDistanceTo');
            tc.close(b1.metricDistanceTo(b2), tc.ref(n, 'md'), 'metricDistanceTo');
            tc.close(b1.getDistanceTo(b2), tc.ref(n, 'gd'), 'getDistanceTo');
            tc.close(b1.killingForm(b2), tc.ref(n, 'kf'), 'killingForm');

            % planes: weights and the bivector rebuilt from the planes
            planes = b1.CanonicalPlaneList;
            tc.verifyEqual(numel(planes), tc.ref(n, 'pcount'));
            tc.close(sort([planes.W]).', tc.ref(n, 'pw'), 'plane weights');
            rebuilt = zeros(n);
            for p = 1:numel(planes)
                rebuilt = rebuilt + planes(p).W * (planes(p).U1 * planes(p).U2.' - planes(p).U2 * planes(p).U1.');
            end
            tc.close(rebuilt, b1.CoefficientsMatrix, 'bivector from planes');
            tc.verifyEqual(numel(b1.SupportPlanes), tc.ref(n, 'spcount'));
            tc.close(sort([bs.CanonicalPlaneList.W]).', tc.ref(n, 'pws'), 'simple plane weights');

            [s, la] = b1.determinant();
            tc.verifyEqual(s, tc.ref(n, 'dets'));
            tc.close(la, tc.ref(n, 'detl'), 'detl');
            [s, la] = b1.pfaffian();
            tc.verifyEqual(s, tc.ref(n, 'pfs'));
            tc.close(la, tc.ref(n, 'pfl'), 'pfl');
            tc.close(b1.pfaffianValue(), tc.ref(n, 'pfv'), 'pfaffianValue');
            tc.close(bs.pfaffianValue(), tc.ref(n, 'pfvs'), 'pfaffianValue simple');

            near = sp.bivector(tc.ref(n, 'cs') + 1e-7 * tc.ref(n, 'c1'));
            tc.verifyEqual(b1.isSimpleBlade(), logical(tc.ref(n, 'simple1')));
            tc.verifyEqual(bs.isSimpleBlade(), logical(tc.ref(n, 'simples')));
            tc.verifyEqual(near.isSimpleBlade(), logical(tc.ref(n, 'simplenear')));
            tc.verifyEqual(b1.isSimpleBladeDeterministic(), logical(tc.ref(n, 'det1')));
            tc.verifyEqual(bs.isSimpleBladeDeterministic(), logical(tc.ref(n, 'dets_')));
            tc.verifyEqual(near.isSimpleBladeDeterministic(), logical(tc.ref(n, 'detnear')));
            tc.verifyEqual(near.isSimpleBladeDeterministic(1e-6), logical(tc.ref(n, 'detnear_tol')));

            tc.needSubspace();
            can = b1.getCanonicalSubspaces();
            tc.verifyEqual(cellfun(@(s) s.Weight, can).', tc.ref(n, 'canw'));
            canpl = tc.ref(n, 'canpl');
            for i = 1:numel(can)
                tc.close(GrassmannBivectorSimilitudeTest.pluecker(can{i}), canpl(:, i), sprintf('canonical subspace %d', i));
            end
            comm = b1.getCommutingSubspaces();
            tc.verifyEqual(numel(comm), tc.ref(n, 'commcount'));
            tc.close(GrassmannBivectorSimilitudeTest.plueckerSum(comm, nchoosek(n, 2)), tc.ref(n, 'commsum'), 'commuting subspaces');
            tc.verifyEqual(numel(b1.getInvariantSubspaces()), numel(comm));
            tc.verifyEqual(numel(b1.decomposeToBlades()), numel(comm));
        end

        function bivectorExponentials(tc, n)
            sp = tc.space(n);
            b1 = sp.bivector(tc.ref(n, 'c1'));
            x = tc.ref(n, 'x');
            tc.close(b1.expAsMatrix(), tc.ref(n, 'expm'), 'expAsMatrix');
            tc.close(b1.exp().getIsometryMatrix(), tc.ref(n, 'expsim'), 'exp similitude');
            tc.close(b1.getCayleyTransformRotor(), tc.ref(n, 'cay'), 'Cayley');
            tc.close(b1.applyExponential(0.3, x), tc.ref(n, 'aes'), 'applyExponential small t');
            tc.close(b1.applyExponential(4.0, x), tc.ref(n, 'aeb'), 'applyExponential large t');
            tc.close(b1.applyExponentialViaTaylor(x), tc.ref(n, 'aet'), 'applyExponentialViaTaylor');
            tc.close(b1.applyExponentialClosedForm(4.0, x), tc.ref(n, 'aecf'), 'applyExponentialClosedForm');
            tc.close(b1.applyExponentialViaKrylov(x, 0.7, n), tc.ref(n, 'kry'), 'Krylov m = n');
            tc.close(b1.applyExponentialViaKrylov(x, 0.7, 2), tc.ref(n, 'kry2'), 'Krylov m = 2');
            half = sp.bivector(0.5 * tc.ref(n, 'c1'));
            tc.close(sp.bivectorFromRotorMatrix(half.expAsMatrix()).CoefficientsMatrix, tc.ref(n, 'logexp'), 'log(exp(B))');
            tc.verifyEqual(b1.applyExponential(0, x), x);
            tc.verifyError(@() b1.applyExponential(Inf, x), 'nuga:ValueError');
            tc.verifyError(@() b1.applyExponentialViaKrylov(x, 1, 0), 'nuga:ValueError');
        end

        function bivectorLieAndMaps(tc, n)
            sp = tc.space(n);
            b1 = sp.bivector(tc.ref(n, 'c1'));
            b2 = sp.bivector(tc.ref(n, 'c2'));
            bs = sp.bivector(tc.ref(n, 'cs'));
            x = tc.ref(n, 'x');
            tc.close(b1.commutator(b2).CoefficientsMatrix, tc.ref(n, 'comm'), 'commutator');
            tc.close(b1.adjointAction(b2).CoefficientsMatrix, tc.ref(n, 'comm'), 'adjointAction');
            tc.close(cm(bch(b1 * 0.2, b2 * 0.3)), tc.ref(n, 'bch'), 'bchCombinator');
            half1 = sp.bivector(0.5 * tc.ref(n, 'c1'));
            half2 = sp.bivector(0.5 * tc.ref(n, 'c2'));
            tc.close(half1.slerp(half2, 0.3).CoefficientsMatrix, tc.ref(n, 'slerp'), 'slerp');
            tc.verifyEqual(half1.slerp(half2, 0).CoefficientsMatrix, half1.CoefficientsMatrix);
            tc.verifyEqual(half1.slerp(half2, 1).CoefficientsMatrix, half2.CoefficientsMatrix);
            mm = tc.ref(n, 'mm');
            tc.close(b1.mapUsing(mm).CoefficientsMatrix, tc.ref(n, 'mapusing'), 'mapUsing');
            tc.close(b1.reflectInHyperplane(tc.ref(n, 'nrm')).CoefficientsMatrix, tc.ref(n, 'refhyp'), 'reflectInHyperplane');
            g = sp.similitude(tc.ref(n, 'N3'), 1.7);
            tc.close(b1.mapUsing(g).CoefficientsMatrix, b1.mapUsing(g.getSimilarityMatrix()).CoefficientsMatrix, 'mapUsing similitude');
            tc.close(b1.applyMatrix(x), tc.ref(n, 'am'), 'applyMatrix');
            tc.close(b1.leftContractionWithVector(x), tc.ref(n, 'lc'), 'leftContraction');
            tc.close(b1.rightContractionWithVector(x), tc.ref(n, 'rc'), 'rightContraction');
            tc.close(b1.projectVector(x), tc.ref(n, 'proj'), 'projectVector');
            tc.close(b1.rejectionOfVector(x), tc.ref(n, 'rej'), 'rejectionOfVector');
            tc.close(b1.solveSupport(b1.applyMatrix(x)), tc.ref(n, 'solve'), 'solveSupport');
            tc.close(bs.projectVector(x), tc.ref(n, 'projs'), 'projectVector simple');
            tc.needSubspace();
            tc.close(b1.reflectInSubspace(sp.subspace(tc.ref(n, 'subb'))).CoefficientsMatrix, tc.ref(n, 'refsub'), 'reflectInSubspace');
        end

        % ------------------------------------------------------------- similitudes

        function similitudeMaps(tc, n)
            sp = tc.space(n);
            n3 = tc.ref(n, 'N3');
            n4 = tc.ref(n, 'N4');
            x = tc.ref(n, 'x');
            g3 = sp.similitude(n3, 1.7);
            g4 = sp.similitude(n4, 1.3);
            b1 = sp.bivector(tc.ref(n, 'c1'));
            tc.verifyEqual(g3.Count, 3);
            tc.verifyEqual(g3.SpaceDimensions, n);
            tc.verifyEqual(g3.ScalingFactor, 1.7);
            tc.verifyEqual(g3.ReflectionVectorsMatrix, n3);
            tc.verifyEqual(g3.getReflectionVector(2), n3(:, 2));
            tc.verifyEqual(g3.Unit, tc.ref(n, 'g3unit'));
            tc.verifyEqual(g3.NormsSq, tc.ref(n, 'g3nsq'));
            tc.close(g3.getSimilarityMatrix(), tc.ref(n, 'g3sim'), 'similarity');
            tc.close(g3.getIsometryMatrix(), tc.ref(n, 'g3iso'), 'isometry');
            tc.close(g4.getSimilarityMatrix(), tc.ref(n, 'g4sim'), 'similarity g4');
            tc.close(sm(g3 * g4), tc.ref(n, 'compose'), 'compose');
            tc.close(g3.compose(g4).getSimilarityMatrix(), tc.ref(n, 'compose'), 'compose');
            tc.close(g3.getInverse().getSimilarityMatrix(), tc.ref(n, 'inverse'), 'inverse');
            tc.close(sm(g4 / g3), tc.ref(n, 'divide'), 'divide');
            tc.close(g3.mapVector(x), tc.ref(n, 'mapv'), 'mapVector');
            tc.close(g3.mapColumnVectors(tc.ref(n, 'vecm')), tc.ref(n, 'mapcols'), 'mapColumnVectors');
            tc.close(g3.mapBivector(b1).CoefficientsMatrix, tc.ref(n, 'mapbiv'), 'mapBivector');
            tc.close(g3.mapSimilitude(g4).getSimilarityMatrix(), tc.ref(n, 'mapsim'), 'mapSimilitude');
            tc.close(g3.normalizeReflections().ReflectionVectorsMatrix, tc.ref(n, 'normrefl'), 'normalizeReflections');
            tc.close(g3.reflectInHyperplane(tc.ref(n, 'nrm')).ReflectionVectorsMatrix, tc.ref(n, 'refhypn'), 'reflectInHyperplane');
            tc.close(g3.withScalingFactor(0.5).getSimilarityMatrix(), tc.ref(n, 'withs'), 'withScalingFactor');
            tc.verifyEqual(g3.toString(), tc.ref(n, 'g3repr'));
            % empty normals and errors
            id = sp.similitude([], 2.0);
            tc.verifyEqual(id.Count, 0);
            tc.verifyEqual(id.getSimilarityMatrix(), 2 * eye(n));
            tc.verifyError(@() sp.similitude(zeros(n + 1, 0)), 'nuga:ValueError');
            tc.verifyError(@() sp.similitude(zeros(n, 1)), 'nuga:RuntimeError');
            tc.verifyError(@() sp.similitude(n3, Inf), 'nuga:ValueError');
            tc.verifyError(@() sp.similitude(n3, 0).getInverse(), 'nuga:ZeroDivisionError');
            tc.needSubspace();
            tc.close(g3.reflectInSubspace(sp.subspace(tc.ref(n, 'subb'))).ReflectionVectorsMatrix, tc.ref(n, 'refsubn'), 'reflectInSubspace');
            msub = sp.subspace(tc.ref(n, 'subb'), 1.5);
            tc.close(GrassmannBivectorSimilitudeTest.pluecker(g3.mapSubspace(msub)), tc.ref(n, 'mapsub'), 'mapSubspace');
            tc.close(g3.mapSubspace(msub).Weight, tc.ref(n, 'mapsubw'), 'mapSubspace weight');
            tc.close(GrassmannBivectorSimilitudeTest.pluecker(g4.mapSubspace(msub)), tc.ref(n, 'mapsub4'), 'mapSubspace g4');
            hyp = g3.getReflectionHyperplanes();
            hyppl = tc.ref(n, 'hyppl');
            tc.verifyEqual(numel(hyp), 3);
            for i = 1:numel(hyp)
                tc.close(GrassmannBivectorSimilitudeTest.pluecker(hyp{i}), hyppl(:, i), sprintf('hyperplane %d', i));
            end
        end

        function similitudeLogAndPredicates(tc, n)
            sp = tc.space(n);
            g3 = sp.similitude(tc.ref(n, 'N3'), 1.7);
            g4 = sp.similitude(tc.ref(n, 'N4'), 1.3);
            g1 = sp.similitude(tc.ref(n, 'N4'), 1.0);
            tc.verifyEqual(g3.isRotation(), logical(tc.ref(n, 'g3rot')));
            tc.verifyEqual(g4.isRotation(), logical(tc.ref(n, 'g4rot')));
            tc.verifyEqual(g1.isRotation(), logical(tc.ref(n, 'g1rot')));
            tc.verifyEqual(g4.isScaledRotation(), logical(tc.ref(n, 'g4srot')));
            tc.verifyEqual(g4.hasBivectorLogarithm(), logical(tc.ref(n, 'g4log')));
            tc.verifyEqual(g3.IsProperRotation, logical(tc.ref(n, 'g3proper')));
            tc.verifyEqual(g4.IsProperRotation, logical(tc.ref(n, 'g4proper')));
            tc.verifyTrue(isnan(g3.getPrimaryRotationAngle()) && isnan(tc.ref(n, 'g3angle')));
            tc.close(g4.getPrimaryRotationAngle(), tc.ref(n, 'g4angle'), 'primary angle');
            tc.close(g4.getLogarithmMatrix(), tc.ref(n, 'g4logm'), 'logarithm');
            tc.close(g4.getLogarithmBivector().CoefficientsMatrix, tc.ref(n, 'g4logb'), 'logarithm bivector');
            tc.verifyError(@() g3.getLogarithmMatrix(), 'nuga:RuntimeError');
        end

        function similitudeEigen(tc, n)
            sp = tc.space(n);
            tc.needSubspace();
            g4 = sp.similitude(tc.ref(n, 'N4'), 1.3);
            vecs = g4.getInvariantVectorSubspaces();
            tc.verifyEqual(numel(vecs), tc.ref(n, 'invvcount'));
            pv = zeros(n);
            for i = 1:numel(vecs)
                pv = pv + vecs{i}.BasisMatrix * vecs{i}.BasisMatrix.';
            end
            tc.close(pv, tc.ref(n, 'invvproj'), 'invariant vectors', 1e-9);
            planes = g4.getInvariantBivectorSubspaces();
            tc.verifyEqual(numel(planes), tc.ref(n, 'invpcount'));
            ref = tc.ref(n, 'invpproj');
            for i = 1:numel(planes)
                q = planes{i}.BasisMatrix;
                pr = q * q.';
                d = arrayfun(@(j) norm(pr - ref(:, :, j), 'fro'), 1:size(ref, 3));
                tc.verifyLessThan(min(d), 1e-9, sprintf('invariant plane %d', i));
                tc.verifyTrue(g4.isInvariantSubspace(planes{i}));
            end
            tc.verifyEqual(g4.isInvariantSubspace(sp.subspace(tc.ref(n, 'subb'), 1.5)), logical(tc.ref(n, 'invsubr')));
            ev = g4.getEigenvectors();
            lam = [ev.Eigenvalue].';
            ref = tc.ref(n, 'eigvals');
            tc.verifyEqual(numel(lam), numel(ref));
            if numel(lam) == numel(ref)
                tc.verifyEqual(lam(GrassmannBivectorSimilitudeTest.angleKey(lam)), ...
                    ref(GrassmannBivectorSimilitudeTest.angleKey(ref)), 'AbsTol', 1e-9, 'eigenvalues');
            end
            % real eigenvectors are unit; a complex pair (a + bi, vr), (a - bi, vi) gives the
            % eigenvector vr + i*vi of a + bi, with |vr|^2 + |vi|^2 = 1
            iso = g4.getIsometryMatrix();
            i = 1;
            while i <= numel(ev)
                lam = ev(i).Eigenvalue;
                if abs(imag(lam)) <= 1e-12
                    tc.verifyEqual(norm(ev(i).Eigenvector), 1, 'AbsTol', 1e-12);
                    tc.verifyEqual(iso * ev(i).Eigenvector, real(lam) * ev(i).Eigenvector, 'AbsTol', 1e-9);
                    i = i + 1;
                else
                    tc.verifyEqual(ev(i + 1).Eigenvalue, conj(lam));
                    z = ev(i).Eigenvector + 1i * ev(i + 1).Eigenvector;
                    tc.verifyEqual(norm(z), 1, 'AbsTol', 1e-12);
                    tc.verifyEqual(iso * z, lam * z, 'AbsTol', 1e-9);
                    i = i + 2;
                end
            end
            es = g4.getStandardEigenspaces();
            keys = [es.Eigenvalue].';
            dims = arrayfun(@(e) e.Subspace.SubspaceDimensions, es).';
            refk = tc.ref(n, 'stdeig');
            refd = tc.ref(n, 'stdeigdim');
            tc.verifyEqual(numel(keys), numel(refk));
            if numel(keys) == numel(refk)
                k1 = GrassmannBivectorSimilitudeTest.angleKey(keys);
                k2 = GrassmannBivectorSimilitudeTest.angleKey(refk);
                tc.verifyEqual(keys(k1), refk(k2), 'AbsTol', 1e-9);
                tc.verifyEqual(dims(k1), refd(k2));
            end
        end
    end
end

function c = cm(b)
% coefficient matrix of a bivector expression
c = b.CoefficientsMatrix;
end

function m = sm(g)
% similarity matrix of a similitude expression
m = g.getSimilarityMatrix();
end

function z = bch(a, b)
z = a.bchCombinator(b);
end
