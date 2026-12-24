classdef KernelsTest < matlab.unittest.TestCase
    %KERNELSTEST nuga.kernels against NuGApy reference data (tools/reference/gen_kernels.py).
    %   Fixed-lane-order and compensated kernels must agree bit for bit; LAPACK-based
    %   ones to rounding.

    properties
        R
    end

    methods (TestClassSetup)
        function load(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.R = load(fullfile(here, 'data_kernels.mat'));
        end
    end

    methods (Test)
        function laneAndCompensatedScalars(tc)
            for n = [1 3 4 7 8 13 37 129 300]
                a = tc.R.(sprintf('a%d', n)); b = tc.R.(sprintf('b%d', n)); d = tc.R.(sprintf('d%d', n));
                tc.verifyEqual(nuga.kernels.Utils.dot(a, b), tc.R.(sprintf('dot%d', n)), sprintf('dot n=%d', n));
                tc.verifyEqual(nuga.kernels.Utils.diagonalDot(a, b, d), tc.R.(sprintf('diagdot%d', n)), sprintf('diagonalDot n=%d', n));
                tc.verifyEqual(nuga.kernels.Utils.dot2(a, b), tc.R.(sprintf('dot2_%d', n)), sprintf('dot2 n=%d', n));
                tc.verifyEqual(nuga.kernels.Utils.diagonalDot2(a, b, d), tc.R.(sprintf('diagdot2_%d', n)), sprintf('diagonalDot2 n=%d', n));
                tc.verifyEqual(nuga.kernels.Utils.diagonalDistanceSquared2(a, b, d), tc.R.(sprintf('dist2_%d', n)), sprintf('dist2 n=%d', n));
                tc.verifyEqual(nuga.kernels.Utils.neumaierSum(a), tc.R.(sprintf('neum%d', n)), sprintf('neumaier n=%d', n));
                tc.verifyEqual(nuga.kernels.Utils.numpySum(a), tc.R.(sprintf('npsum%d', n)), sprintf('numpySum n=%d', n));
                tc.verifyEqual(nuga.kernels.Accuracy.compensatedDot(a, b), tc.R.(sprintf('cdot%d', n)), sprintf('compensatedDot n=%d', n));
            end
        end

        function laneMatrices(tc)
            r = tc.R;
            tc.verifyEqual(nuga.kernels.Utils.crossProduct(r.B, r.X), r.cross);
            tc.verifyEqual(nuga.kernels.Utils.symmetricGram(r.B, r.MB), r.gram);
            tc.verifyEqual(nuga.kernels.Utils.symmetricCongruenceLane(r.Q, r.dq), r.congl);
            tc.verifyEqual(nuga.kernels.Utils.symmetricMultiply(r.Msym, r.xv), r.smulv);
            tc.verifyEqual(nuga.kernels.Utils.symmetricMultiply(r.Msym, r.Xm), r.smulm);
        end

        function versorKernels(tc)
            r = tc.R;
            tc.verifyEqual(nuga.kernels.Accuracy.applyVersorInPlace(r.vx, r.vn, r.vco, r.vnsq, 1.7), r.versor);
            tc.verifyEqual(nuga.kernels.Accuracy.mapColumns(r.vM, r.vn, r.vco, r.vnsq, 0.9), r.mapcols);
            tc.verifyEqual(nuga.kernels.Accuracy.mapBivector(r.vB, r.vn, r.vco, r.vnsq, 1.3), r.mapbiv, ...
                'AbsTol', 1e-13 * max(1, max(abs(r.mapbiv(:)))));
        end

        function reflectionFactorization(tc)
            for tag = {'e', 'm', 'g'}
                t = tag{1};
                iso = tc.R.(['iso_' t]); eta = tc.R.(['eta_' t]);
                N = nuga.kernels.Reflections.factorizeIsometryIntoReflections(iso, eta, numel(eta));
                tc.verifySize(N, size(tc.R.(['refl_' t])), ['reflections ' t]);
                if strcmp(t, 'e')
                    % The elimination of a definite metric has no free choice. The other normals depend on LAPACK.
                    tc.verifyEqual(N, tc.R.(['refl_' t]), 'AbsTol', 1e-12, ['reflections ' t]);
                end
                P = eye(numel(eta));
                for k = 1:size(N, 2)
                    v = N(:, k);
                    P = P - (P * v) * ((2.0 / sum(eta .* v .^ 2)) * (eta .* v).');
                end
                tc.verifyEqual(P, iso, 'AbsTol', 1e-12 * max(1, norm(iso)) ^ 2, ['product of reflections ' t]);
            end
        end

        function linalg(tc)
            r = tc.R;
            L = @(x) max(1, max(abs(x(:))));
            E = nuga.kernels.Linalg.expOfSkewSymmetric(r.K);
            tc.verifyEqual(E, r.expK, 'AbsTol', 1e-13);
            tc.verifyEqual(nuga.kernels.Linalg.logOfOrthogonal(r.expK), r.logR, 'AbsTol', 1e-12 * L(r.logR));
            tc.verifyEqual(nuga.kernels.Linalg.symmetricPseudoInverse(r.G, 1e-10), r.spinv, 'AbsTol', 1e-10 * L(r.spinv));
            tc.verifyEqual(nuga.kernels.Linalg.euclideanPrincipalAngles(r.Fa, r.Fb), r.pang, 'AbsTol', 1e-13);
            tc.verifyEqual(nuga.kernels.Linalg.largestPrincipalSine(r.Fa, r.Fb), r.psine, 'AbsTol', 1e-14);
            tc.verifyEqual(nuga.kernels.Linalg.optimalEuclideanSubspaceRotation(r.Fa, r.Fb), r.subrot, 'AbsTol', 1e-13);
            % Procrustes maps of k < n frames are unique only on the frame span: compare their action
            Rr = nuga.kernels.Linalg.optimalEuclideanFrameRotation(r.Fa, r.Fb);
            Ri = nuga.kernels.Linalg.optimalEuclideanFrameIsometry(r.Fa, r.Fb);
            tc.verifyEqual(Rr * r.Fa, r.frot * r.Fa, 'AbsTol', 1e-13);
            tc.verifyEqual(Ri * r.Fa, r.fiso * r.Fa, 'AbsTol', 1e-13);
            tc.verifyEqual(Rr.' * Rr, eye(size(Rr, 1)), 'AbsTol', 1e-13);
            tc.verifyEqual(det(Rr), 1, 'AbsTol', 1e-12);
            N = nuga.kernels.Linalg.nullSpaceBasis(r.Sg, 1e-10);
            tc.verifyEqual(size(N), size(r.nulls));
            tc.verifyEqual(N * N.', r.nulls * r.nulls.', 'AbsTol', 1e-13);   % projectors, not bases
            tc.verifyEqual(nuga.kernels.Utils.pinv(r.Sg), r.pinvS, 'AbsTol', 1e-12 * L(r.pinvS));
        end
    end
end
