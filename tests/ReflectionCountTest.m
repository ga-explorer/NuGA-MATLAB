classdef ReflectionCountTest < matlab.unittest.TestCase
    %REFLECTIONCOUNTTEST Number and accuracy of the reflections of a similitude that is built from an isometry matrix.
    %   The smallest number is rank(A - I) for a non-degenerate metric (Scherk's theorem), two more if the span of the
    %   normals is totally isotropic, and one more for each dimension of im(A - I) in the radical. The Python tests
    %   test_reflection_count.py and the C# test class ReflectionCountTests check the same cases.

    methods (TestClassSetup)
        function addRoot(~)
            %ADDROOT Put the package on the path.
            addpath(fileparts(fileparts(mfilename('fullpath'))));
        end
    end

    methods (Test)
        function productsOfReflectionsAreRecoveredWithTheSameCount(tc)
            rng = RandStream('mt19937ar', 'Seed', 11);
            signatures = [3 0; 0 4; 6 0; 1 1; 2 1; 4 1; 2 2; 3 3; 5 2];
            for signature = signatures.'
                space = nuga.CanonicalQuadraticSpace.fromSignature(signature(1), signature(2), 0);
                n = space.Dimensions;
                for count = 0:n
                    for trial = 1:5
                        tc.check(space, randomReflectionProduct(rng, space.MetricMatrix, count), count, 200.0);
                    end
                end
                % More than n reflections are reduced to at most n, with the same parity.
                tc.check(space, randomReflectionProduct(rng, space.MetricMatrix, n + 1), n - 1, 2000.0);
                tc.check(space, randomReflectionProduct(rng, space.MetricMatrix, n + 4), n, 2000.0);
            end
        end

        function degenerateMetricsNeedAtMostNReflections(tc)
            rng = RandStream('mt19937ar', 'Seed', 12);
            signatures = [2 0 1; 3 0 1; 1 1 1; 2 1 1; 2 0 2; 3 1 2];
            for signature = signatures.'
                space = nuga.CanonicalQuadraticSpace.fromSignature(signature(1), signature(2), signature(3));
                n = space.Dimensions;
                for count = 0:n + 2
                    for trial = 1:5
                        isometry = randomReflectionProduct(rng, space.MetricMatrix, count);
                        actual = space.similitudeFromIsometryMatrix(isometry, 1.0).Count;
                        tc.verifyLessThanOrEqual(actual, min(n, count));
                        tc.verifyEqual(mod(actual, 2), mod(count, 2));
                        tc.check(space, isometry, actual, 2000.0);
                    end
                end
            end
        end

        function everySpaceClassGivesTheSmallestCount(tc)
            rng = RandStream('mt19937ar', 'Seed', 13);
            frame = randn(rng, 5) + 3 * eye(5);
            metric = frame.' * diag([1, 1, 1, -1, -1]) * frame;
            spaces = {nuga.GrassmannSpace.grassmann(5), nuga.EuclideanQuadraticSpace.euclidean(5), ...
                nuga.CanonicalQuadraticSpace.fromSignature(3, 2, 0), nuga.WittQuadraticSpace.witt(3, 2), ...
                nuga.WittQuadraticSpace.witt(4, 1), nuga.SylvesterQuadraticSpace.sylvester((metric + metric.') / 2)};
            for i = 1:numel(spaces)
                space = spaces{i};
                if i == 1
                    metric = eye(5);
                else
                    metric = space.MetricMatrix;
                end
                for count = 0:5
                    tc.check(space, randomReflectionProduct(rng, metric, count), count, 2000.0);
                end
            end
        end

        function motorsOfProjectiveGeometricAlgebra(tc)
            space = nuga.CanonicalQuadraticSpace.fromSignature(3, 0, 1);
            translation = eye(4);
            translation(4, 1:3) = [0.5, -2.0, 1.0];
            tc.check(space, translation, 2, 200.0);
            for angle = [1.0, 1e-4, 1e-8, 1e-12]
                % A translation in the plane of the rotation only moves the axis. A translation along the axis gives a screw.
                motor = eye(4);
                motor(1:2, 1:2) = [cos(angle), -sin(angle); sin(angle), cos(angle)];
                motor(4, 1:2) = [0.3, -1.0];
                tc.check(space, motor, 2, 200.0);
                motor(4, 3) = 2.0;
                tc.check(space, motor, 4, 200.0);
            end
        end

        function boostsKeepTheirAccuracy(tc)
            rng = RandStream('mt19937ar', 'Seed', 14);
            space = nuga.CanonicalQuadraticSpace.fromSignature(4, 1, 0);
            for rapidity = [1e-8, 1.0, 10.0]
                boost = eye(5);
                boost([1 5], [1 5]) = [cosh(rapidity), sinh(rapidity); sinh(rapidity), cosh(rapidity)];
                tc.check(space, boost, 2, 200.0);
                for trial = 1:10
                    [q, ~] = qr(randn(rng, 4));
                    isometry = boost * blkdiag(q, 1);
                    count = space.similitudeFromIsometryMatrix(isometry, 1.0).Count;
                    tc.verifyLessThanOrEqual(count, 5);
                    tc.check(space, isometry, count, 200.0);
                end
            end
        end

        function twoMoreReflectionsForAnIsotropicImage(tc)
            % exp(u ^ v) with orthogonal null vectors u and v: rank(A - I) = 2, but every vector of the image is null.
            space = nuga.CanonicalQuadraticSpace.fromSignature(2, 2, 0);
            u = [1; 0; 1; 0];
            v = [0; 1; 0; 1];
            tc.check(space, eye(4) + 0.7 * (u * v.' - v * u.') * space.MetricMatrix, 4, 200.0);
        end

        function nullTranslationInThreeDimensionsNeedsFourReflections(tc)
            % The only isometries that need more than n reflections.
            space = nuga.CanonicalQuadraticSpace.fromSignature(1, 1, 1);
            tc.check(space, [1 0 0; 0 1 0; 1 1 1], 4, 200.0);
        end

        function largeOrthogonalMatrices(tc)
            rng = RandStream('mt19937ar', 'Seed', 15);
            for n = [30, 100]
                [q, ~] = qr(randn(rng, n));
                isImproper = det(q) < 0;
                count = n - double(isImproper ~= (mod(n, 2) == 1));
                tc.check(nuga.EuclideanQuadraticSpace.euclidean(n), q, count, 1.0);
            end
        end

        function matricesWithoutAFactorizationAreRejected(tc)
            degenerate = nuga.CanonicalQuadraticSpace.fromSignature(2, 0, 1);
            tc.verifyError(@() degenerate.similitudeFromIsometryMatrix(diag([1, 1, 2]), 1.0), 'nuga:RuntimeError');

            % The rounding errors of this matrix are larger than its small eigenvalue, so no factorization can reproduce it.
            space = nuga.CanonicalQuadraticSpace.fromSignature(2, 1, 0);
            normals = [1.0, 0.6; 0.0, 0.8; 1.0 - 1e-9, 1.0 - 1e-9];
            product = reflection(normals(:, 1), space.MetricMatrix) * reflection(normals(:, 2), space.MetricMatrix);
            tc.verifyError(@() space.similitudeFromIsometryMatrix(product, 1.0), 'nuga:RuntimeError');
            tc.verifyError(@() nuga.kernels.Reflections.factorizeIsometryIntoReflections([1 0; 0 NaN], [1; 1], 2), ...
                'nuga:ValueError');
        end
    end

    methods (Access = private)
        function check(tc, space, isometry, count, limit)
            %CHECK The similitude has count reflections and reproduces the matrix up to its condition number.
            similitude = space.similitudeFromIsometryMatrix(isometry, 1.0);
            tc.verifyEqual(similitude.Count, count, class(space));
            bound = limit * eps * size(isometry, 1) * max(1.0, norm(isometry)) ^ 2;
            tc.verifyLessThanOrEqual(norm(similitude.getIsometryMatrix() - isometry, 'fro'), bound, class(space));
        end
    end
end

function h = reflection(normal, metric)
%REFLECTION Matrix of the reflection x - 2*<x, n>/<n, n>*n.
covector = metric * normal;
h = eye(numel(normal)) - normal * covector.' * (2.0 / (covector.' * normal));
end

function product = randomReflectionProduct(rng, metric, count)
%RANDOMREFLECTIONPRODUCT Product of count reflections with random normals that are not close to null.
n = size(metric, 1);
product = eye(n);
while count > 0
    normal = randn(rng, n, 1);
    covector = metric * normal;
    if abs(covector.' * normal) >= 0.25 * norm(normal) * norm(covector)
        product = product * reflection(normal, metric);
        count = count - 1;
    end
end
end
