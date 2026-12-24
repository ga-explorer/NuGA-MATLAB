classdef QuadraticBivectorSimilitudeTest < matlab.unittest.TestCase
    %QUADRATICBIVECTORSIMILITUDETEST nuga.QuadraticBivector (Euclidean, Canonical, Sylvester and
    %   Witt families) and nuga.QuadraticSimilitude against NuGApy reference data
    %   (tools/reference/gen_quadratic_bivector_similitude.py).
    %
    %   Spaces: Euclidean n = 2..5; canonical definite, indefinite and degenerate diagonals;
    %   Sylvester (Minkowski, semi-Euclidean, Galilean, general symmetric indefinite and
    %   degenerate metrics); Witt (p, q) = (1,1), (2,1), (3,1), (2,2), (3,2).
    %
    %   Non-unique results are compared through invariants: blade decompositions as the
    %   bivector rebuilt from the blades, subspaces as weighted Pluecker coordinates, plane
    %   lists as counts, sorted |weights| and rebuilt bivectors. The coefficient arithmetic
    %   and the compensated module kernels agree bit for bit. Tests that need a space class
    %   are skipped (assumption failure) while that class does not exist.

    properties
        R
    end

    properties (TestParameter)
        tag = {'E2', 'E3', 'E4', 'E5', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', ...
            'S1', 'S2', 'S3', 'S4', 'S5', 'W1', 'W2', 'W3', 'W4', 'W5'}
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.R = load(fullfile(here, 'data_quadratic_bivector_similitude.mat'));
        end
    end

    methods (Access = private)
        function v = ref(tc, tag, name)
            v = tc.R.(sprintf('%s_%s', tag, name));
        end

        function tf = has(tc, tag, name)
            tf = isfield(tc.R, sprintf('%s_%s', tag, name));
        end

        function close(tc, actual, expected, msg, rel)
            if nargin < 5
                rel = 1e-11;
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

        function check(tc, tag, name, fn, rel)
            % reference value <tag>_<name>, or the error recorded as <tag>_<name>_err
            if nargin < 5
                rel = 1e-11;
            end
            errName = sprintf('%s_%s_err', tag, name);
            if isfield(tc.R, errName)
                tc.verifyError(fn, ['nuga:' strtrim(tc.R.(errName))], sprintf('%s %s', tag, name));
                return;
            end
            tc.close(fn(), tc.ref(tag, name), sprintf('%s %s', tag, name), rel);
        end

        function sp = space(tc, tag)
            kind = tc.ref(tag, 'kind');
            args = tc.ref(tag, 'args');
            switch kind
                case 'euclidean'
                    tc.need('nuga.EuclideanQuadraticSpace');
                    sp = nuga.EuclideanQuadraticSpace.euclidean(args);
                case 'canonical'
                    tc.need('nuga.CanonicalQuadraticSpace');
                    sp = nuga.CanonicalQuadraticSpace.canonical(args);
                case 'sylvester_minkowski'
                    tc.need('nuga.SylvesterQuadraticSpace');
                    sp = nuga.SylvesterQuadraticSpace.minkowski(args);
                case 'sylvester_semi_euclidean'
                    tc.need('nuga.SylvesterQuadraticSpace');
                    sp = nuga.SylvesterQuadraticSpace.semiEuclidean(args(1), args(2));
                case 'sylvester_galilean'
                    tc.need('nuga.SylvesterQuadraticSpace');
                    sp = nuga.SylvesterQuadraticSpace.galilean(args);
                case 'sylvester_matrix'
                    tc.need('nuga.SylvesterQuadraticSpace');
                    sp = nuga.SylvesterQuadraticSpace.sylvester(args);
                case 'witt'
                    tc.need('nuga.WittQuadraticSpace');
                    sp = nuga.WittQuadraticSpace.witt(args(1), args(2));
            end
            tc.assertEqual(sp.MetricMatrix, tc.ref(tag, 'metric'), 'AbsTol', 1e-12, [tag ' metric']);
        end

        function need(tc, cls)
            tc.assumeTrue(exist(cls, 'class') == 8, sprintf('%s is not available yet.', cls));
            tc.assumeTrue(exist('nuga.QuadraticSpace', 'class') == 8, 'nuga.QuadraticSpace is not available yet.');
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

        function r = rebuildBlades(subs, n)
            r = zeros(n);
            for i = 1:numel(subs)
                q = subs{i}.BasisMatrix;
                r = r + (q(:, 1) * q(:, 2).' - q(:, 2) * q(:, 1).') * subs{i}.Weight;
            end
        end

        function r = rebuildPlanes(planes, n)
            r = zeros(n);
            for i = 1:numel(planes)
                r = r + (planes(i).U1 * planes(i).U2.' - planes(i).U2 * planes(i).U1.') * planes(i).W;
            end
        end
    end

    methods (Test)
        % ------------------------------------------------ independent of the spaces

        function moduleHelpers(tc)
            r = tc.R;
            tc.verifyEqual(nuga.QuadraticBivector.toExactSkewDense(r.h_noisy), r.h_exactskew);
            tc.verifyEqual(nuga.QuadraticBivector.enforceSkewInPlace(r.h_noisy), r.h_exactskew);
            tc.verifyError(@() nuga.QuadraticBivector.toExactSkewDense(ones(2, 3)), 'nuga:ValueError');
            % compensated -(1/2) tr(A*B): bit for bit
            tc.verifyEqual(nuga.QuadraticBivector.negativeHalfTraceOfProduct(r.h_a, r.h_b), r.h_nht);
            tc.verifyEqual(nuga.QuadraticBivector.negativeHalfTraceOfProduct(r.h_noisy, r.h_noisy.'), r.h_nht2);
            % canonical helpers
            [w, v] = nuga.CanonicalBivector.jacobiEigen(r.h_sym);
            tc.close(w, r.h_jw, 'jacobi eigenvalues', 1e-13);
            tc.close(v, r.h_jv, 'jacobi eigenvectors', 1e-12);
            tc.verifyEqual(nuga.CanonicalBivector.clusterValues(r.h_cvals, 1e-9), r.h_cluster);
            pl = nuga.CanonicalBivector.tryOrthonormalPlane(r.h_pa, r.h_pb, 0.7, 1e-9);
            tc.close(pl.U1, r.h_pe1, 'plane e1');
            tc.close(pl.U2, r.h_pe2, 'plane e2');
            tc.close(pl.W, r.h_pw, 'plane weight');
            tc.verifyEmpty(nuga.CanonicalBivector.tryOrthonormalPlane(r.h_pa, 2 * r.h_pa, 0.7, 1e-9));
            tc.verifyEqual(r.h_pnone, 1);
            for t = {'md1', 'md2', 'md3'}
                g = t{1};
                c = r.(['h_' g '_c']);
                eta = r.(['h_' g '_eta']);
                planes = nuga.CanonicalBivector.tryDecomposeMetricCommuting(c, eta, norm(c, 'fro'));
                tc.verifyEqual(double(~isstruct(planes)), r.(['h_' g '_none']), ['metric commuting ' g]);
                if isstruct(planes) && isfield(r, ['h_' g '_count'])
                    tc.verifyEqual(numel(planes), r.(['h_' g '_count']), ['plane count ' g]);
                    tc.close(QuadraticBivectorSimilitudeTest.rebuildPlanes(planes, numel(eta)), ...
                        r.(['h_' g '_rebuild']), ['metric commuting rebuild ' g], 1e-10);
                end
            end
        end

        % --------------------------------------------------------------- bivectors

        function bivectorBasics(tc, tag)
            sp = tc.space(tag);
            n = sp.Dimensions;
            b1 = sp.bivector(tc.ref(tag, 'c1'));
            b2 = sp.bivector(tc.ref(tag, 'c2'));
            bs = sp.bivector(tc.ref(tag, 'cs'));
            tc.verifyClass(b1, ['nuga.' tc.ref(tag, 'cls')]);
            tc.verifyEqual(b1.Grade, 2);
            tc.verifyEqual(b1.Dimensions, n);
            tc.verifySameHandle(b1.BaseSpace, sp);
            tc.verifyEqual(b1.CoefficientsMatrix, tc.ref(tag, 'b1c'));
            tc.close(b1.GeneratorMatrix, tc.ref(tag, 'gen'), 'generator');
            tc.close(b1.getIsometryGeneratorMatrix(), tc.ref(tag, 'iso'), 'iso');
            tc.close(b1.get2formMatrix(), tc.ref(tag, 'twoform'), '2-form');
            tc.verifyEqual(b1.toString(), tc.ref(tag, 'repr'));
            % arithmetic: bit for bit
            cm = @(b) b.CoefficientsMatrix;
            tc.verifyEqual(cm(b1 + b2), tc.ref(tag, 'plus'));
            tc.verifyEqual(cm(b1 - b2), tc.ref(tag, 'minus'));
            tc.verifyEqual(cm(b1 * 2.5), tc.ref(tag, 'mul'));
            tc.verifyEqual(cm(2.5 .* b1), tc.ref(tag, 'mul'));
            tc.verifyEqual(cm(-0.75 * b1), tc.ref(tag, 'rmul'));
            tc.verifyEqual(cm(b1 / 3.0), tc.ref(tag, 'div'));
            tc.verifyEqual(cm(b1 ./ 3.0), tc.ref(tag, 'div'));
            tc.verifyEqual(cm(-b1), tc.ref(tag, 'neg'));
            tc.check(tag, 'normalize', @() cm(b1.normalize()));
            % in place (mutates the handle)
            t = sp.bivector(tc.ref(tag, 'c1'));
            t.addInPlace(b2);
            tc.verifyEqual(t.CoefficientsMatrix, tc.ref(tag, 'ipadd'));
            tc.close(t.GeneratorMatrix, tc.ref(tag, 'ipaddgen'), 'generator after addInPlace');
            t.subtractInPlace(bs);
            tc.verifyEqual(t.CoefficientsMatrix, tc.ref(tag, 'ipsub'));
            t.scaleInPlace(-0.5);
            tc.verifyEqual(t.CoefficientsMatrix, tc.ref(tag, 'ipscale'));
            tc.close(t.normSquared(), tc.ref(tag, 'ipscalens'), 'normSquared after scaleInPlace');
            t.normalizeInPlace();
            tc.close(t.CoefficientsMatrix, tc.ref(tag, 'ipnorm'), 'normalizeInPlace');
            % errors
            tc.verifyError(@() t.scaleInPlace(Inf), 'nuga:ValueError');
            tc.verifyError(@() sp.bivector(ones(n)), 'nuga:ValueError');
            tc.verifyError(@() sp.bivector(zeros(n + 1)), 'nuga:ValueError');
            tc.verifyError(@() b1 * b2, 'nuga:TypeError');
            tc.verifyError(@() 2 / b1, 'nuga:TypeError');
            tc.verifyError(@() b1.applyMatrix(b2), 'nuga:TypeError');
            tc.verifyError(@() b1.applyMatrix(ones(n + 1, 1)), 'nuga:ValueError');
            % the base class leaves the decompositions to the families
            q = nuga.QuadraticBivector(sp, tc.ref(tag, 'c1'));
            tc.verifyError(@() q.decomposeToBlades(), 'nuga:NotImplementedError');
            tc.verifyError(@() q.getInvariantSubspaces(), 'nuga:NotImplementedError');
            tc.verifyError(@() q.getCommutingSubspaces(), 'nuga:NotImplementedError');
        end

        function bivectorNorms(tc, tag)
            sp = tc.space(tag);
            b1 = sp.bivector(tc.ref(tag, 'c1'));
            b2 = sp.bivector(tc.ref(tag, 'c2'));
            bs = sp.bivector(tc.ref(tag, 'cs'));
            tc.close(b1.normSquared(), tc.ref(tag, 'ns'), 'normSquared');
            tc.close(bs.normSquared(), tc.ref(tag, 'nss'), 'normSquared simple');
            tc.close(b1.magnitude(), tc.ref(tag, 'mag'), 'magnitude');
            tc.close(b1.quadBladeNormSquared(), tc.ref(tag, 'qbn'), 'quadBladeNormSquared', 1e-10);
            tc.close(bs.quadBladeNormSquared(), tc.ref(tag, 'qbns'), 'quadBladeNormSquared simple', 1e-10);
            tc.close(b1.innerProduct(b2), tc.ref(tag, 'ip'), 'innerProduct');
            tc.close(b1.metricDistanceTo(b2), tc.ref(tag, 'md'), 'metricDistanceTo');
            tc.close(b1.euclideanDistanceTo(b2), tc.ref(tag, 'ed'), 'euclideanDistanceTo');
            tc.close(b1.getDistanceTo(b2), tc.ref(tag, 'gd'), 'getDistanceTo');
            tc.close(b1.killingForm(b2), tc.ref(tag, 'kf'), 'killingForm');
            d = b1.getGaBasisScalarDictionary(2.0);
            tc.verifyEqual([d.Value].', tc.ref(tag, 'dictv'));
            tc.verifyEqual(vertcat(d.Indices), tc.ref(tag, 'dictk'));
            e = b1.enumerateIndexed();
            tc.verifyEqual(numel(e), b1.Dimensions * (b1.Dimensions - 1) / 2);
            [s, la] = b1.determinant();
            tc.verifyEqual(s, tc.ref(tag, 'dets'), 'determinant sign');
            tc.close(la, tc.ref(tag, 'detl'), 'determinant log');
            [s, la] = b1.pfaffian();
            tc.verifyEqual(s, tc.ref(tag, 'pfs'), 'pfaffian sign');
            tc.close(la, tc.ref(tag, 'pfl'), 'pfaffian log');
            tc.close(b1.pfaffianValue(), tc.ref(tag, 'pfv'), 'pfaffianValue');
            tc.close(bs.pfaffianValue(), tc.ref(tag, 'pfvs'), 'pfaffianValue simple', 1e-10);
            near = sp.bivector(tc.ref(tag, 'cs') + 1e-7 * tc.ref(tag, 'c1'));
            tc.verifyEqual(double(b1.isSimpleBlade()), tc.ref(tag, 'simple1'), 'isSimpleBlade');
            tc.verifyEqual(double(bs.isSimpleBlade()), tc.ref(tag, 'simples'), 'isSimpleBlade simple');
            tc.verifyEqual(double(near.isSimpleBlade()), tc.ref(tag, 'simplenear'), 'isSimpleBlade near');
            can = b1.getCanonicalSubspaces();
            tc.verifyEqual(cellfun(@(c) c.Weight, can).', tc.ref(tag, 'canw'));
            pl = zeros(numel(tc.ref(tag, 'canpl')) / numel(can), numel(can));
            for i = 1:numel(can)
                pl(:, i) = QuadraticBivectorSimilitudeTest.pluecker(can{i});
            end
            tc.close(pl, tc.ref(tag, 'canpl'), 'canonical subspaces');
        end

        function bivectorDecompositions(tc, tag)
            sp = tc.space(tag);
            n = sp.Dimensions;
            b1 = sp.bivector(tc.ref(tag, 'c1'));
            bs = sp.bivector(tc.ref(tag, 'cs'));
            calls = {'dec', @() b1.decomposeToBlades(); 'inv', @() b1.getInvariantSubspaces(); ...
                'comm', @() b1.getCommutingSubspaces(); 'decs', @() bs.decomposeToBlades()};
            for i = 1:size(calls, 1)
                nm = calls{i, 1};
                subs = calls{i, 2}();
                tc.verifyEqual(numel(subs), tc.ref(tag, [nm 'count']), [tag ' ' nm ' count']);
                for j = 1:numel(subs)
                    tc.verifyEqual(subs{j}.SubspaceDimensions, 2, [tag ' ' nm ' grade']);
                end
                tc.close(QuadraticBivectorSimilitudeTest.rebuildBlades(subs, n), tc.ref(tag, [nm 'rebuild']), ...
                    [tag ' ' nm ' rebuild'], 1e-10);
                again = calls{i, 2}();   % second call: cached result
                tc.verifyEqual(numel(again), numel(subs), [tag ' ' nm ' cached count']);
            end
            if tc.has(tag, 'plcount')
                pl = b1.CanonicalPlaneList;
                tc.verifyEqual(numel(pl), tc.ref(tag, 'plcount'), 'plane count');
                tc.close(QuadraticBivectorSimilitudeTest.rebuildPlanes(pl, n), tc.ref(tag, 'plrebuild'), 'planes rebuild', 1e-10);
                tc.close(sort(abs([pl.W])).', tc.ref(tag, 'plabsw'), 'plane |weights|', 1e-10);
                for i = 1:numel(pl)
                    tc.verifyEqual([pl(i).U1, pl(i).U2].' * [pl(i).U1, pl(i).U2], eye(2), 'AbsTol', 1e-12, 'orthonormal plane');
                end
            end
            if strcmp(tc.ref(tag, 'cls'), 'EuclideanBivector')
                near = sp.bivector(tc.ref(tag, 'cs') + 1e-7 * tc.ref(tag, 'c1'));
                sr = b1.getSchurReduction();
                tc.close(sort(sr.Rates), tc.ref(tag, 'schurrates'), 'Schur rates');
                tc.verifyEqual(sr.Q.' * sr.Q, eye(n), 'AbsTol', 1e-12, 'Schur Q orthogonal');
                x = tc.ref(tag, 'x');
                y = nuga.EuclideanBivector.schurApplyForwardToVector(sr, x);
                tc.close(nuga.EuclideanBivector.schurApplyInverseToVector(sr, y), x, 'Schur round trip');
                tc.verifyEqual(double(b1.isSimpleBladeDeterministic()), tc.ref(tag, 'det1'));
                tc.verifyEqual(double(bs.isSimpleBladeDeterministic()), tc.ref(tag, 'detsd'));
                tc.verifyEqual(double(near.isSimpleBladeDeterministic()), tc.ref(tag, 'detnear'));
                tc.verifyEqual(double(near.isSimpleBladeDeterministic(1e-6)), tc.ref(tag, 'detneartol'));
                tc.close(b1.applyExponentialClosedForm(4.0, x), tc.ref(tag, 'aecf'), 'applyExponentialClosedForm', 1e-10);
            end
        end

        function bivectorExponentials(tc, tag)
            sp = tc.space(tag);
            n = sp.Dimensions;
            b1 = sp.bivector(tc.ref(tag, 'c1'));
            x = tc.ref(tag, 'x');
            tc.check(tag, 'expsim', @() b1.exp().getSimilarityMatrix(), 1e-10);
            tc.check(tag, 'expm', @() b1.expAsMatrix(), 1e-10);
            tc.check(tag, 'cay', @() b1.getCayleyTransformRotor(), 1e-10);
            tc.check(tag, 'aes', @() b1.applyExponential(0.3, x));
            tc.check(tag, 'aeb', @() b1.applyExponential(4.0, x), 1e-10);
            tc.check(tag, 'aet', @() b1.applyExponentialViaTaylor(x));
            tc.check(tag, 'kry', @() b1.applyExponentialViaKrylov(x, 0.7, n), 1e-10);
            tc.check(tag, 'kry2', @() b1.applyExponentialViaKrylov(x, 0.7, 2), 1e-10);
            half = sp.bivector(0.5 * tc.ref(tag, 'c1'));
            tc.check(tag, 'halfexp', @() half.expAsMatrix(), 1e-10);
            tc.verifyEqual(b1.applyExponential(0.0, x), x);
            tc.verifyError(@() b1.applyExponential(NaN, x), 'nuga:ValueError');
            tc.verifyError(@() b1.applyExponentialViaKrylov(x, 0.7, 0), 'nuga:ValueError');
            tc.verifyEqual(b1.applyExponentialViaKrylov(zeros(n, 1), 0.7, 2), zeros(n, 1));
        end

        function bivectorLieAndMaps(tc, tag)
            sp = tc.space(tag);
            b1 = sp.bivector(tc.ref(tag, 'c1'));
            b2 = sp.bivector(tc.ref(tag, 'c2'));
            tc.close(b1.commutator(b2).CoefficientsMatrix, tc.ref(tag, 'comm'), 'commutator');
            tc.close(b1.adjointAction(b2).CoefficientsMatrix, tc.ref(tag, 'adj'), 'adjointAction');
            bx = b1 * 0.2;
            tc.close(bx.bchCombinator(b2 * 0.3).CoefficientsMatrix, tc.ref(tag, 'bch'), 'bchCombinator');
            half = sp.bivector(0.5 * tc.ref(tag, 'c1'));
            tc.check(tag, 'slerp', @() half.slerp(sp.bivector(0.5 * tc.ref(tag, 'c2')), 0.3).CoefficientsMatrix, 1e-9);
            tc.verifyEqual(half.slerp(b2, 0.0).CoefficientsMatrix, tc.ref(tag, 'slerp0'));
            tc.verifyEqual(half.slerp(b2, 1.0).CoefficientsMatrix, tc.ref(tag, 'slerp1'));
            tc.verifyError(@() half.slerp(b2, NaN), 'nuga:ValueError');
            tc.close(b1.mapUsing(tc.ref(tag, 'mm')).CoefficientsMatrix, tc.ref(tag, 'mapusing'), 'mapUsing');
            g = sp.similitude(tc.ref(tag, 'nsim'), 1.3);
            tc.close(b1.mapUsing(g).CoefficientsMatrix, tc.ref(tag, 'mapusingsim'), 'mapUsing similitude');
            tc.close(b1.reflectInHyperplane(tc.ref(tag, 'nrm')).CoefficientsMatrix, tc.ref(tag, 'refhyp'), 'reflectInHyperplane');
            tc.check(tag, 'refsub', @() b1.reflectInSubspace(sp.subspace(tc.ref(tag, 'subb'))).CoefficientsMatrix, 1e-10);
        end

        function bivectorVectorApplications(tc, tag)
            sp = tc.space(tag);
            b1 = sp.bivector(tc.ref(tag, 'c1'));
            bs = sp.bivector(tc.ref(tag, 'cs'));
            x = tc.ref(tag, 'x');
            tc.close(b1.applyMatrix(x), tc.ref(tag, 'am'), 'applyMatrix');
            tc.close(b1.applyMatrix(x.'), tc.ref(tag, 'am'), 'applyMatrix (row)');
            tc.close(b1.leftContractionWithVector(x), tc.ref(tag, 'lc'), 'leftContractionWithVector');
            tc.close(b1.rightContractionWithVector(x), tc.ref(tag, 'rc'), 'rightContractionWithVector');
            tc.check(tag, 'proj', @() b1.projectVector(x), 1e-9);
            tc.check(tag, 'rej', @() b1.rejectionOfVector(x), 1e-9);
            tc.check(tag, 'solve', @() b1.solveSupport(b1.applyMatrix(x)), 1e-9);
            tc.check(tag, 'projs', @() bs.projectVector(x), 1e-9);
            tc.check(tag, 'solves', @() bs.solveSupport(bs.applyMatrix(x)), 1e-9);
            if tc.has(tag, 'cr')
                br = sp.bivector(tc.ref(tag, 'cr'));
                tc.check(tag, 'projr', @() br.projectVector(x), 1e-8);
                tc.check(tag, 'solver', @() br.solveSupport(br.applyMatrix(x)), 1e-8);
                tc.check(tag, 'rejr', @() br.rejectionOfVector(x), 1e-8);
            end
        end

        % ------------------------------------------------------------- similitudes

        function similitudeMaps(tc, tag)
            sp = tc.space(tag);
            n3 = tc.ref(tag, 'N3');
            n4 = tc.ref(tag, 'N4');
            x = tc.ref(tag, 'x');
            g3 = sp.similitude(n3, 1.7);
            g4 = sp.similitude(n4, 1.3);
            b1 = sp.bivector(tc.ref(tag, 'c1'));
            tc.verifyClass(g3, ['nuga.' tc.ref(tag, 'gcls')]);
            tc.verifyTrue(isa(g3, 'nuga.QuadraticSimilitude') && isa(g3, 'nuga.GrassmannSimilitude'));
            tc.verifyEqual(g3.Unit, tc.ref(tag, 'g3unit'));
            tc.close(g3.Conormals, tc.ref(tag, 'g3co'), 'co-normals');
            tc.close(g3.NormsSq, tc.ref(tag, 'g3nsq'), 'norms squared');
            tc.close(g3.getSimilarityMatrix(), tc.ref(tag, 'g3sim'), 'similarity matrix');
            tc.close(g3.getIsometryMatrix(), tc.ref(tag, 'g3iso'), 'isometry matrix');
            tc.close(g4.getSimilarityMatrix(), tc.ref(tag, 'g4sim'), 'similarity matrix g4');
            gc = g3 * g4;
            tc.close(gc.getSimilarityMatrix(), tc.ref(tag, 'compose'), 'compose');
            tc.close(g3.getInverse().getSimilarityMatrix(), tc.ref(tag, 'inverse'), 'inverse');
            gd = g4 / g3;
            tc.close(gd.getSimilarityMatrix(), tc.ref(tag, 'divide'), 'divide');
            tc.close(g3.mapVector(x), tc.ref(tag, 'mapv'), 'mapVector');
            tc.close(g3.mapColumnVectors(tc.ref(tag, 'vecm')), tc.ref(tag, 'mapcols'), 'mapColumnVectors');
            tc.close(g3.mapBivector(b1).CoefficientsMatrix, tc.ref(tag, 'mapbiv'), 'mapBivector');
            tc.verifyClass(g3.mapBivector(b1), class(b1));
            tc.close(g3.mapSimilitude(g4).getSimilarityMatrix(), tc.ref(tag, 'mapsim'), 'mapSimilitude');
            tc.close(g3.normalizeReflections().ReflectionVectorsMatrix, tc.ref(tag, 'normrefl'), 'normalizeReflections');
            tc.close(g3.reflectInHyperplane(tc.ref(tag, 'nrm')).ReflectionVectorsMatrix, tc.ref(tag, 'refhypn'), 'reflectInHyperplane');
            tc.close(g3.withScalingFactor(0.5).getSimilarityMatrix(), tc.ref(tag, 'withs'), 'withScalingFactor');
            tc.check(tag, 'refsubn', @() g3.reflectInSubspace(sp.subspace(tc.ref(tag, 'subb'))).ReflectionVectorsMatrix, 1e-10);
            msub = sp.subspace(tc.ref(tag, 'subb'), 1.5);
            tc.check(tag, 'mapsub', @() QuadraticBivectorSimilitudeTest.pluecker(g3.mapSubspace(msub)), 1e-10);
            tc.check(tag, 'mapsub4', @() QuadraticBivectorSimilitudeTest.pluecker(g4.mapSubspace(msub)), 1e-10);
            tc.check(tag, 'invsub', @() double(g4.isInvariantSubspace(msub)));
            tc.verifyEqual(g3.toString(), tc.ref(tag, 'g3repr'));
            tc.verifyEqual(g4.toString(), tc.ref(tag, 'g4repr'));
        end

        function similitudePredicatesAndLogs(tc, tag)
            sp = tc.space(tag);
            g3 = sp.similitude(tc.ref(tag, 'N3'), 1.7);
            g4 = sp.similitude(tc.ref(tag, 'N4'), 1.3);
            tc.verifyEqual(double(g3.isRotation()), tc.ref(tag, 'g3rot'));
            tc.verifyEqual(double(g4.isRotation()), tc.ref(tag, 'g4rot'));
            tc.verifyEqual(double(g4.isScaledRotation()), tc.ref(tag, 'g4srot'));
            tc.verifyEqual(double(g3.isInIdentityComponent()), tc.ref(tag, 'g3ident'));
            tc.verifyEqual(double(g4.isInIdentityComponent()), tc.ref(tag, 'g4ident'));
            tc.verifyEqual(g3.countNegativeNormReflections(), tc.ref(tag, 'g3neg'));
            tc.verifyEqual(g4.countNegativeNormReflections(), tc.ref(tag, 'g4neg'));
            tc.verifyEqual(double(g3.hasBivectorLogarithm()), tc.ref(tag, 'g3hlog'));
            tc.verifyEqual(double(g4.hasBivectorLogarithm()), tc.ref(tag, 'g4hlog'));
            tc.verifyEqual(double(g3.IsProperRotation), tc.ref(tag, 'g3proper'));
            tc.check(tag, 'g3angle', @() g3.getPrimaryRotationAngle(), 1e-9);
            tc.check(tag, 'g4angle', @() g4.getPrimaryRotationAngle(), 1e-9);
            tc.check(tag, 'g4logm', @() g4.getLogarithmMatrix(), 1e-9);
            tc.check(tag, 'g3logm', @() g3.getLogarithmMatrix(), 1e-9);
            % a rotation exp(0.3*B) and its logarithm
            small = sp.bivector(0.3 * tc.ref(tag, 'c1'));
            rot = small.exp();
            tc.close(rot.getSimilarityMatrix(), tc.ref(tag, 'rotsim'), 'exp similitude', 1e-10);
            rot2 = sp.similitude(tc.ref(tag, 'rotnormals'), 1.0);
            tc.verifyEqual(double(rot2.isRotation()), tc.ref(tag, 'rotrot'));
            tc.verifyEqual(double(rot2.isInIdentityComponent()), tc.ref(tag, 'rotident'));
            tc.verifyEqual(double(rot2.hasBivectorLogarithm()), tc.ref(tag, 'rothlog'));
            tc.check(tag, 'rotlogm', @() rot2.getLogarithmMatrix(), 1e-9);
            tc.check(tag, 'rotlogb', @() rot2.getLogarithmBivector().CoefficientsMatrix, 1e-9);
            tc.check(tag, 'rotangle', @() rot2.getPrimaryRotationAngle(), 1e-9);
            if ~tc.has(tag, 'rotlogm_err')
                % log(exp(L)) = L (the coefficients themselves are not recoverable on null pairs of a degenerate metric)
                tc.close(rot2.getLogarithmMatrix(), 0.3 * tc.ref(tag, 'gen'), 'log(exp(L)) = L', 1e-9);
            end
        end

        function similitudeErrors(tc, tag)
            sp = tc.space(tag);
            n4 = tc.ref(tag, 'N4');
            bad = n4;
            bad(1, 3) = NaN;
            tc.check(tag, 'errnan', @() sp.similitude(bad, 1.0));
            zero = n4;
            zero(:, 2) = 0.0;
            tc.check(tag, 'errzero', @() sp.similitude(zero, 1.0));
            tc.check(tag, 'errrows', @() sp.similitude(ones(sp.Dimensions + 1, 2), 1.0));
            tc.check(tag, 'errscale', @() sp.similitude(n4, Inf));
            if tc.has(tag, 'nullnormals')
                tc.check(tag, 'errnull', @() sp.similitude(tc.ref(tag, 'nullnormals'), 1.0));
            end
            % messages quote 1-based indices
            try
                sp.similitude(zero, 1.0);
            catch ME
                tc.verifySubstring(ME.message, 'index 2 is zero');
            end
            % no reflections: identity similitude
            g0 = sp.similitude([], 2.0);
            tc.verifyEqual(g0.Count, 0);
            tc.verifyEqual(g0.getSimilarityMatrix(), 2.0 * eye(sp.Dimensions));
            b1 = sp.bivector(tc.ref(tag, 'c1'));
            g3 = sp.similitude(tc.ref(tag, 'N3'), 1.7);
            tc.verifyError(@() g3.reflectInHyperplane(ones(sp.Dimensions + 1, 1)), 'nuga:ValueError');
            if exist('nuga.EuclideanQuadraticSpace', 'class') == 8
                other = nuga.EuclideanQuadraticSpace.euclidean(sp.Dimensions + 1);
                tc.verifyError(@() g3.mapBivector(other.bivector(zeros(sp.Dimensions + 1))), 'nuga:ValueError');
            end
            tc.verifyClass(g3.mapBivector(b1), class(b1));
        end
    end
end
