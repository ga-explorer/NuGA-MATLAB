classdef QuadraticSpaceValidations
    %QUADRATICSPACEVALIDATIONS API-level property checks of nuga.SylvesterQuadraticSpace.
    %   Port of validations/quadratic_space_validations.py (C# Validations/QuadraticSpaceValidations.cs)
    %   over Euclidean, Minkowski, Galilean, random positive / indefinite and degenerate diagonal
    %   spaces and their dense (rotated) forms.
    %
    %   FluentAssertions become nuga.validations.EuclideanValidations.check / checkEqual and lt
    %   (all raise nuga:AssertionError). Each check seeds its own CsRandom(space.Dimensions) as in
    %   C#. Random.Shared in getSpaces becomes an explicit seeded source so a run is reproducible.
    %   Checks commented out of the C# ValidateAll are ported (EXTRA_VALIDATIONS) but not run by
    %   validateAll. Every check takes the space and returns nothing; it raises on failure.
    %
    %   f = nuga.validations.QuadraticSpaceValidations.validateAll(11, 0, @(s) [], false);
    %   f = nuga.validations.QuadraticSpaceValidations.validateAll(11, 0, [], false, ...
    %           nuga.validations.QuadraticSpaceValidations.CORRECTED_VALIDATIONS());
    %
    %   ALL_VALIDATIONS, CORRECTED_VALIDATIONS and EXTRA_VALIDATIONS return cells of function
    %   handles; KNOWN_CSHARP_DEFECTS returns a struct array (Check, Predicate, Reason) of the C#
    %   check defects, keyed by the MATLAB check name. Python indices become 1-based (basisVector,
    %   basisColumnVectors, metricMatrixItem, metricMatrixDiagonalItem, basisSubspace).

    % ================================================================== helpers
    methods (Static)
        function lt(value, bound, message)
            %LT Raise nuga:AssertionError unless value < bound.
            if nargin < 3, message = ''; end
            v = double(value);
            if ~(v < bound)
                r = @nuga.PlaneExponential.pyFloatRepr;
                error('nuga:AssertionError', '%s (expected < %s, got %s)', message, r(double(bound)), r(v));
            end
        end
    end

    methods (Static, Hidden)
        function x = fro(m)
            %FRO Frobenius norm (Python _fro).
            m = double(m);
            x = norm(m(:));
        end

        function r = rng(space)
            %RNG The check's random source CsRandom(space.Dimensions) (Python _rng).
            r = nuga.validations.CsRandom(space.Dimensions);
        end

        function r = expOfScaled(bivector, factor)
            %EXPOFSCALED (bivector * factor).expAsMatrix().
            scaled = bivector * factor;
            r = scaled.expAsMatrix();
        end

        function d = spectralDiagonal(space)
            %SPECTRALDIAGONAL The eigenvalue diagonal of M in the space's own frame, s .* eta.
            %   C# reads BaseMetricSpace.MetricMatrixDiagonal, which equals s .* eta only because C#
            %   Diagonal(d) stores d itself in the canonical base.
            eta = double(space.BaseMetricSpace.MetricMatrixDiagonal);
            d = double(space.SquaredScalingVector(:)) .* eta(:);
        end

        function check(condition, message)
            %CHECK nuga.validations.EuclideanValidations.check.
            if nargin < 2, message = ''; end
            nuga.validations.EuclideanValidations.check(condition, message);
        end

        function checkEqual(actual, expected, message)
            %CHECKEQUAL nuga.validations.EuclideanValidations.checkEqual.
            if nargin < 3, message = ''; end
            nuga.validations.EuclideanValidations.checkEqual(actual, expected, message);
        end
    end

    % ================================================================== 1. properties and matrices
    methods (Static)
        function quadraticPropertiesConsistent(space)
            %QUADRATICPROPERTIESCONSISTENT Classification flags against the spectral diagonal.
            V = nuga.validations.QuadraticSpaceValidations;
            dim = space.Dimensions;
            tol = space.Tolerances;
            d = V.spectralDiagonal(space);
            V.checkEqual(space.IsNonDiagonal, ~space.IsDiagonal);
            V.checkEqual(space.IsEuclidean, all(abs(d - 1.0) <= tol.Equivalence));
            if dim >= 2
                headOnes = all(abs(d(1:end - 1) - 1.0) <= tol.Equivalence);
                V.checkEqual(space.IsMinkowski, headOnes && abs(d(end) + 1.0) <= tol.Equivalence);
                V.checkEqual(space.IsGalilean, headOnes && abs(d(end)) <= tol.Equivalence);
            else
                V.check(~space.IsMinkowski);
                V.check(~space.IsGalilean);
            end
            V.checkEqual(space.IsPositiveDefinite, all(d > tol.Zero));
            V.checkEqual(space.IsDegenerate, any(abs(d) <= tol.Rank));
            V.checkEqual(space.IsNonEuclidean, ~space.IsEuclidean);
            V.checkEqual(space.IsNonEuclideanDiagonal, space.IsDiagonal && ~space.IsEuclidean);
        end

        function metricMatrixIsConsistent(space)
            %METRICMATRIXISCONSISTENT M is symmetric; diagonal entries or eigenvalues match the diagonal.
            V = nuga.validations.QuadraticSpaceValidations;
            m = space.MetricMatrix;
            dim = space.Dimensions;
            tol = space.Tolerances;
            V.checkEqual(size(m), [dim, dim]);
            V.lt(V.fro(m - m'), tol.Equivalence);
            if space.IsDiagonal
                d = space.getMetricMatrixDiagonal();
                for i = 1:dim
                    for j = 1:dim
                        if i == j
                            V.lt(abs(m(i, j) - d(i)), tol.Equivalence);
                        else
                            V.lt(abs(m(i, j)), tol.Equivalence);
                        end
                    end
                end
                return;
            end
            actual = sort(eig((m + m') / 2));
            expected = sort(V.spectralDiagonal(space));
            for k = 1:min(numel(actual), numel(expected))
                V.lt(abs(actual(k) - expected(k)), tol.Geometric);
            end
        end

        function metricMatrixInverseCorrect(space)
            %METRICMATRIXINVERSECORRECT M * M^-1 = I (a degenerate metric must not throw).
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsDegenerate
                V.lt(V.fro(space.MetricMatrix * space.MetricMatrixInverse - eye(space.Dimensions)), ...
                    space.Tolerances.Geometric);
            else
                x = space.MetricMatrixInverse; %#ok<NASGU>   must not throw
            end
        end

        function metricMatrixDeterminantCorrect(space)
            %METRICMATRIXDETERMINANTCORRECT [sign, logAbs, value] against det(M) (C# check, with its log|det| defect).
            V = nuga.validations.QuadraticSpaceValidations;
            tol = space.Tolerances;
            d = space.MetricMatrixDeterminant;
            logAbs = d(2);
            value = d(3);
            expected = det(space.MetricMatrix);
            V.lt(abs(value - expected), tol.Equivalence);
            if value ~= 0.0
                valueInverse = 1.0 / value;
            else
                valueInverse = Inf;
            end
            if abs(expected) > tol.Zero
                V.lt(abs(valueInverse - 1.0 / expected), 10000 * tol.Equivalence);
            else
                V.check(isinf(valueInverse));
            end
            if expected > 0
                V.lt(abs(logAbs - log(abs(expected))), tol.Equivalence);
            end
        end

        % ============================================================== 2. inner product, norm, distance
        function innerProductMatchesFormula(space)
            %INNERPRODUCTMATCHESFORMULA innerProduct(u, v) = u' M v.
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            m = space.MetricMatrix;
            for k = 1:10
                u = rng.realVector(space.Dimensions);
                v = rng.realVector(space.Dimensions);
                V.lt(abs(space.innerProduct(u, v) - u' * (m * v)), space.Tolerances.Equivalence);
            end
        end

        function normSquaredMatchesInnerProduct(space)
            %NORMSQUAREDMATCHESINNERPRODUCT normSquared(v) = innerProduct(v, v).
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            for k = 1:10
                v = rng.realVector(space.Dimensions);
                V.lt(abs(space.normSquared(v) - space.innerProduct(v, v)), space.Tolerances.Equivalence);
            end
        end

        function distanceSquaredMatchesFormula(space)
            %DISTANCESQUAREDMATCHESFORMULA distanceSquared(u, v) = <u - v, u - v>.
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            for k = 1:10
                u = rng.realVector(space.Dimensions);
                v = rng.realVector(space.Dimensions);
                d = u - v;
                V.lt(abs(space.distanceSquared(u, v) - space.innerProduct(d, d)), space.Tolerances.Equivalence);
            end
        end

        function distanceAndNormRelations(space)
            %DISTANCEANDNORMRELATIONS distance = sqrt|distanceSquared|, norm = sqrt|normSquared|.
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            eq = space.Tolerances.Equivalence;
            for k = 1:10
                u = rng.realVector(space.Dimensions);
                v = rng.realVector(space.Dimensions);
                V.lt(abs(space.distance(u, v) - sqrt(abs(space.distanceSquared(u, v)))), eq);
                V.lt(abs(space.norm(u) - sqrt(abs(space.normSquared(u)))), eq);
            end
        end

        function isNullVectorCorrect(space)
            %ISNULLVECTORCORRECT isNullVector(v) agrees with sqrt|<v, v>| <= Zero.
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            z = space.Tolerances.Zero;
            for k = 1:10
                v = rng.realVector(space.Dimensions);
                V.checkEqual(space.isNullVector(v), sqrt(abs(space.normSquared(v))) <= z);
            end
            for i = 1:space.Dimensions
                e = space.basisVector(i);
                if sqrt(abs(space.normSquared(e))) <= z
                    V.check(space.isNullVector(e));
                end
            end
        end

        % ============================================================== 3. bases and subspaces
        function basisVectorCorrect(space)
            %BASISVECTORCORRECT basisVector(i) is e_i.
            V = nuga.validations.QuadraticSpaceValidations;
            eq = space.Tolerances.Equivalence;
            for i = 1:space.Dimensions
                e = space.basisVector(i);
                V.checkEqual(size(e, 1), space.Dimensions);
                for j = 1:space.Dimensions
                    if j == i
                        V.lt(abs(e(j) - 1.0), eq);
                    else
                        V.lt(abs(e(j)), eq);
                    end
                end
            end
        end

        function basisColumnVectorsCorrect(space)
            %BASISCOLUMNVECTORSCORRECT basisColumnVectors(1:min(n, 3)) are the basis columns.
            V = nuga.validations.QuadraticSpaceValidations;
            eq = space.Tolerances.Equivalence;
            indices = 1:min(space.Dimensions, 3);
            mat = space.basisColumnVectors(indices);
            V.checkEqual(size(mat), [space.Dimensions, numel(indices)]);
            for col = 1:numel(indices)
                for row = 1:space.Dimensions
                    if row == indices(col)
                        V.lt(abs(mat(row, col) - 1.0), eq);
                    else
                        V.lt(abs(mat(row, col)), eq);
                    end
                end
            end
        end

        function concatenateBasesCorrect(space)
            %CONCATENATEBASESCORRECT concatenateBases places the subspace bases side by side.
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            eq = space.Tolerances.Equivalence;
            subspaces = {};
            total = 0;
            for k = 1:min(space.Dimensions, 4)
                subspaces{end + 1} = space.subspace(rng.orthogonalMatrix(space.Dimensions, k), 1.0, true); %#ok<AGROW>
                total = total + k;
            end
            combined = space.concatenateBases(subspaces);
            V.checkEqual(size(combined), [space.Dimensions, total]);
            offset = 0;
            for k = 1:numel(subspaces)
                sub = subspaces{k};
                block = combined(:, offset + (1:sub.SubspaceDimensions)) - sub.BasisMatrix;
                V.lt(max(abs(block(:))), eq);
                offset = offset + sub.SubspaceDimensions;
            end
        end

        % ============================================================== 4. metric-weighted ops
        function getQuadraticWeightedVectorMatchesMultiplication(space)
            %GETQUADRATICWEIGHTEDVECTORMATCHESMULTIPLICATION getMetricWeightedVector(v) = M v.
            V = nuga.validations.QuadraticSpaceValidations;
            v = V.rng(space).realVector(space.Dimensions);
            V.lt(norm(space.getMetricWeightedVector(v) - space.MetricMatrix * v), space.Tolerances.Equivalence);
        end

        function getQuadraticWeightedColumnsMatchesMultiplication(space)
            %GETQUADRATICWEIGHTEDCOLUMNSMATCHESMULTIPLICATION getMetricWeightedColumnVectors(B) = M B.
            V = nuga.validations.QuadraticSpaceValidations;
            b = V.rng(space).realMatrix(space.Dimensions, min(space.Dimensions, 5));
            V.lt(V.fro(space.getMetricWeightedColumnVectors(b) - space.MetricMatrix * b), space.Tolerances.Equivalence);
        end

        function getQuadraticGramMatrixMatchesFormula(space)
            %GETQUADRATICGRAMMATRIXMATCHESFORMULA getMetricGramMatrix(B) = B' M B.
            V = nuga.validations.QuadraticSpaceValidations;
            b = V.rng(space).realMatrix(space.Dimensions, min(space.Dimensions, 4));
            V.lt(V.fro(space.getMetricGramMatrix(b) - b' * space.MetricMatrix * b), space.Tolerances.Equivalence);
        end

        function getReciprocalFrameProperty(space)
            %GETRECIPROCALFRAMEPROPERTY A' M A_rec = I (non-degenerate spaces; global random stream, as Python).
            V = nuga.validations.QuadraticSpaceValidations;
            if space.IsDegenerate
                return;
            end
            cols = min(space.Dimensions, 4);
            a = space.randomOrthonormalMatrix();
            a = a(:, 1:cols);
            aRec = space.getReciprocalFrame(a);
            V.lt(V.fro(a' * space.MetricMatrix * aRec - eye(cols)), space.Tolerances.Geometric);
        end

        % ============================================================== 5. orthogonality, alignment
        function isMetricIsometryCheck(space)
            %ISMETRICISOMETRYCHECK C# check: a metric Gram-Schmidt n x k frame must be a metric isometry (C# defect).
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            z = space.Tolerances.Zero;
            if space.IsPositiveDefinite || ~space.IsDegenerate
                k = min(space.Dimensions, 3);
                ortho = rng.realMatrix(space.Dimensions, k);
                for j = 1:k
                    for i = 1:(j - 1)
                        dot = space.innerProduct(ortho(:, j), ortho(:, i));
                        normI = space.normSquared(ortho(:, i));
                        if abs(normI) > z
                            ortho(:, j) = ortho(:, j) - (dot / normI) * ortho(:, i);
                        end
                    end
                    normJ = space.normSquared(ortho(:, j));
                    if abs(normJ) > z
                        ortho(:, j) = ortho(:, j) * (1.0 / sqrt(abs(normJ)));
                    end
                end
                V.check(space.isMetricIsometry(ortho), ...
                    sprintf('Metric Gram%sSchmidt frame must be a metric isometry', char(8211)));
            else
                space.isMetricIsometry(rng.realMatrix(space.Dimensions, 2));   % must not throw
            end
        end

        function alignBasesCheck(space)
            %ALIGNBASESCHECK C# check: reads alignBases' second result as reflection normals (C# defect).
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsPseudoEuclidean
                return;
            end
            rng = V.rng(space);
            geo = space.Tolerances.Geometric;
            k = min(space.Dimensions, 3);
            source = V.expOfScaled(space.randomBivector(rng.Generator), 1.5);
            source = source(:, 1:k);
            r = V.expOfScaled(space.randomBivector(rng.Generator), 0.1);
            target = r * source;
            [aligned, normals] = space.alignBases(source, target);
            V.checkEqual(size(aligned), [space.Dimensions, k]);
            V.checkEqual(size(normals, 1), space.Dimensions);
            V.lt(V.fro(aligned - target), 10000 * geo, 'aligned basis must reproduce the target');
            if ~space.IsDegenerate
                t = nuga.SylvesterSimilitude(space, normals, 1.0).getSimilarityMatrix();
                V.lt(V.fro(t * source - target), 1000 * geo, 'composed reflections must send source onto target');
                for j = 1:size(t, 2)
                    V.lt(abs(space.normSquared(t(:, j)) - space.metricMatrixDiagonalItem(j)), 1000 * geo);
                end
                for i = 1:size(t, 2)
                    for j = (i + 1):size(t, 2)
                        V.lt(abs(space.innerProduct(t(:, i), t(:, j))), 1000 * geo);
                    end
                end
            end
        end

        % ============================================================== 6. isometry, similarity
        function isIsometryMapCheck(space)
            %ISISOMETRYMAPCHECK exp(B) is an isometry map; a random matrix is not.
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsPseudoEuclidean
                return;
            end
            rng = V.rng(space);
            r = V.expOfScaled(space.randomBivector(rng.Generator), 0.1);
            V.check(space.isIsometryMap(r), 'exp(B) must be an isometry');
            V.check(~space.isIsometryMap(rng.realMatrix(space.Dimensions, space.Dimensions)), ...
                'random matrix is not an isometry');
        end

        function isAntiIsometryMapCheck(space)
            %ISANTIISOMETRYMAPCHECK -I is not an anti-isometry of a definite metric; a random matrix must not throw.
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            if space.IsPositiveDefinite
                V.check(~space.isAntiIsometryMap(-eye(space.Dimensions)), '-I is not an anti-isometry');
            end
            space.isAntiIsometryMap(rng.realMatrix(space.Dimensions, space.Dimensions));   % must not throw
        end

        function getSimilarityMapRatioCheck(space)
            %GETSIMILARITYMAPRATIOCHECK 2I has ratio 4 and residual 0; a random matrix gives a finite ratio.
            V = nuga.validations.QuadraticSpaceValidations;
            scale = 2.0;
            [err, sigma] = space.getSimilarityMapRatio(scale * eye(space.Dimensions));
            V.lt(err, space.Tolerances.Geometric);
            V.lt(abs(sigma - scale * scale), space.Tolerances.Equivalence);
            [~, sigma] = space.getSimilarityMapRatio(V.rng(space).realMatrix(space.Dimensions, space.Dimensions));
            V.check(isfinite(sigma));
        end

        function estimateSimilarityScaleCheck(space)
            %ESTIMATESIMILARITYSCALECHECK C# check: expects s^2 from estimateSimilarityScale (C# defect).
            V = nuga.validations.QuadraticSpaceValidations;
            scale = 1.5;
            V.lt(abs(space.estimateSimilarityScale(scale * eye(space.Dimensions)) - scale * scale), ...
                space.Tolerances.Geometric);
        end

        % ============================================================== 7. optimal rotations
        function getOptimalFrameRotationMatrixCheck(space)
            %GETOPTIMALFRAMEROTATIONMATRIXCHECK The optimal rotation is a metric isometry that maps A onto B = R_true A.
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            geo = space.Tolerances.Geometric;
            k = min(space.Dimensions, 5);
            a = rng.realMatrix(space.Dimensions, k);
            if space.IsPositiveDefinite
                f1 = rng.realMatrix(space.Dimensions, space.Dimensions);
                f2 = rng.realMatrix(space.Dimensions, space.Dimensions);
                trueIsometry = space.getOptimalFrameRotationMatrix(f1, f2);
                b = trueIsometry * a;
                r = space.getOptimalFrameRotationMatrix(a, b);
                V.lt(V.fro(r' * space.MetricMatrix * r - space.MetricMatrix), geo);
                V.lt(V.fro(r * a - b), geo * V.fro(b));
            end
        end

        function getOptimalSubspaceRotationMatrixCheck(space)
            %GETOPTIMALSUBSPACEROTATIONMATRIXCHECK The optimal subspace rotation is a metric isometry.
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsPseudoEuclidean
                return;
            end
            rng = V.rng(space);
            k = min(space.Dimensions, 3);
            a = rng.realMatrix(space.Dimensions, k);
            b = rng.realMatrix(space.Dimensions, k);
            if space.IsPositiveDefinite
                r = space.getOptimalSubspaceRotationMatrix(a, b);
                V.lt(V.fro(r' * space.MetricMatrix * r - space.MetricMatrix), space.Tolerances.Geometric);
            end
        end

        function getOptimalFrameRotationMatrixViaNewtonCheck(space)
            %GETOPTIMALFRAMEROTATIONMATRIXVIANEWTONCHECK The Newton optimal rotation is a metric isometry (Euclidean).
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsEuclidean
                return;
            end
            rng = V.rng(space);
            k = min(space.Dimensions, 4);
            a = rng.realMatrix(space.Dimensions, k);
            b = rng.realMatrix(space.Dimensions, k);
            r = space.getOptimalFrameRotationMatrixViaNewton(a, b);
            V.lt(V.fro(r' * space.MetricMatrix * r - space.MetricMatrix), space.Tolerances.Geometric);
        end

        % ============================================================== 8. subspace creation
        function scalarAndPseudoscalarCorrect(space)
            %SCALARANDPSEUDOSCALARCORRECT scalar(2.5) and pseudoscalar(3.0).
            V = nuga.validations.QuadraticSpaceValidations;
            eq = space.Tolerances.Equivalence;
            s = space.scalar(2.5);
            V.checkEqual(s.SubspaceDimensions, 0);
            V.lt(abs(s.Weight - 2.5), eq);
            ps = space.pseudoscalar(3.0);
            V.checkEqual(ps.SubspaceDimensions, space.Dimensions);
            V.lt(abs(ps.Weight - 3.0), eq);
            V.lt(V.fro(ps.BasisMatrix - eye(space.Dimensions)), eq);
        end

        function subspaceAndVectorCorrect(space)
            %SUBSPACEANDVECTORCORRECT vector(v, 2) and subspace(B, 1.5) have the expected weight and basis.
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            eq = space.Tolerances.Equivalence;
            v = rng.realVector(space.Dimensions);
            vecSub = space.vector(v, 2.0);
            V.checkEqual(vecSub.SubspaceDimensions, 1);
            V.lt(abs(vecSub.Weight - 2.0 * norm(v)), eq);
            V.lt(abs(norm(vecSub.BasisMatrix(:, 1)) - 1.0), eq);
            k = min(space.Dimensions, 3);
            sub = space.subspace(rng.realMatrix(space.Dimensions, k), 1.5);
            V.checkEqual(sub.SubspaceDimensions, k);
            q = sub.BasisMatrix;
            d = abs(q' * q - eye(k));
            V.lt(max(d(:)), eq);
        end

        function hyperplaneFromEuclideanNormalCorrect(space)
            %HYPERPLANEFROMEUCLIDEANNORMALCORRECT The hyperplane basis is Euclidean-orthogonal to the normal.
            V = nuga.validations.QuadraticSpaceValidations;
            normal = V.rng(space).realVector(space.Dimensions);
            hyper = space.hyperplaneFromEuclideanNormal(normal, 2.0);
            V.checkEqual(hyper.SubspaceDimensions, space.Dimensions - 1);
            for c = 1:size(hyper.BasisMatrix, 2)
                V.lt(abs(normal' * hyper.BasisMatrix(:, c)), space.Tolerances.Geometric);
            end
            V.lt(abs(hyper.Weight - 2.0 * norm(normal)), space.Tolerances.Equivalence);
        end

        function bivectorSubspaceFromMatrixCorrect(space)
            %BIVECTORSUBSPACEFROMMATRIXCORRECT bivectorSubspaceFromMatrix reproduces the bivector matrix (up to sign).
            V = nuga.validations.QuadraticSpaceValidations;
            biv = space.randomBivectorSubspace(V.rng(space).Generator);
            if abs(biv.Weight) <= space.Tolerances.Zero
                return;
            end
            original = biv.getBivectorMatrix();
            sub = space.bivectorSubspaceFromMatrix(original);
            V.checkEqual(sub.SubspaceDimensions, 2);
            rec = sub.getBivectorMatrix();
            V.lt(min(V.fro(rec - original), V.fro(rec + original)), space.Tolerances.Geometric);
            V.lt(abs(abs(sub.Weight) - abs(biv.Weight)), space.Tolerances.Equivalence);
        end

        % ============================================================== 9. similitudes, bivectors
        function similitudeFromBivectorMatrixCheck(space)
            %SIMILITUDEFROMBIVECTORMATRIXCHECK The similitude of an isometry generator preserves the metric.
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsPseudoEuclidean
                return;
            end
            biv = space.randomBivector(V.rng(space).Generator) * 0.1;
            sim = space.similitudeFromBivectorIsometryGeneratorMatrix(biv.getIsometryGeneratorMatrix());
            r = sim.getSimilarityMatrix();
            m = space.MetricMatrix;
            if abs(sim.ScalingFactor - 1.0) < space.Tolerances.Equivalence
                expected = m;
            else
                expected = sim.ScalingFactor ^ 2 * m;
            end
            V.lt(V.fro(r' * m * r - expected), space.Tolerances.Geometric);
        end

        function similitudeFromIsometryMatrixCheck(space)
            %SIMILITUDEFROMISOMETRYMATRIXCHECK similitudeFromIsometryMatrix(exp(B)) reproduces exp(B).
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsPseudoEuclidean
                return;
            end
            r = V.expOfScaled(space.randomBivector(V.rng(space).Generator), 0.1);
            sim = space.similitudeFromIsometryMatrix(r, 1.0);
            V.lt(V.fro(r - sim.getSimilarityMatrix()), space.Tolerances.Geometric);
        end

        function similitudeFromSimilarityMatrixCheck(space)
            %SIMILITUDEFROMSIMILARITYMATRIXCHECK similitudeFromSimilarityMatrix(1.5 exp(B)) reproduces it, scale 1.5.
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsPseudoEuclidean || space.IsDegenerate
                return;
            end
            r = V.expOfScaled(space.randomBivector(V.rng(space).Generator), 0.1);
            s = 1.5 * r;
            sim = space.similitudeFromSimilarityMatrix(s);
            V.lt(V.fro(s - sim.getSimilarityMatrix()), 10 * space.Tolerances.Geometric);
            V.lt(abs(sim.ScalingFactor - 1.5), space.Tolerances.Equivalence);
        end

        function similitudeFromBivectorCheck(space)
            %SIMILITUDEFROMBIVECTORCHECK similitudeFromBivector(blade, 1.5) is a similarity of ratio 1.5^2.
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            u = space.randomVector(rng.Generator);
            v = space.randomVector(rng.Generator);
            sub = space.bivectorSubspace(u.BasisMatrix(:, 1), v.BasisMatrix(:, 1), 2.0);
            sim = space.similitudeFromBivector(sub, 1.5);
            r = sim.getSimilarityMatrix();
            m = space.MetricMatrix;
            V.lt(V.fro(r' * m * r - sim.ScalingFactor ^ 2 * m), 10 * space.Tolerances.Geometric);
        end

        function identitySimilitudeCheck(space)
            %IDENTITYSIMILITUDECHECK identitySimilitude(f) is f I.
            V = nuga.validations.QuadraticSpaceValidations;
            f = 2.435;
            sim = space.identitySimilitude(f);
            V.lt(V.fro(sim.getSimilarityMatrix() - f * eye(space.Dimensions)), space.Tolerances.Equivalence);
            V.lt(abs(sim.ScalingFactor - f), space.Tolerances.Equivalence);
        end

        % ============================================================== 10. rotor logarithms (extra)
        function bivectorSubspaceFromRotorMatrixRoundtrip(space)
            %BIVECTORSUBSPACEFROMROTORMATRIXROUNDTRIP log(exp(B)) of a small 2-blade bivector (not run by validateAll).
            V = nuga.validations.QuadraticSpaceValidations;
            if space.IsDegenerate
                return;
            end
            biv = space.bivectorFromSubspace(space.randomBivectorSubspace(V.rng(space).Generator)) * 0.05;
            r = biv.expAsMatrix();
            recovered = space.bivectorFromRotorMatrix(r);
            V.lt(V.fro(r - recovered.expAsMatrix()), space.Tolerances.Geometric);
            V.lt(V.fro(biv.CoefficientsMatrix - recovered.CoefficientsMatrix), space.Tolerances.Geometric * 10);
        end

        function bivectorFromRotorMatrixRoundtrip(space)
            %BIVECTORFROMROTORMATRIXROUNDTRIP log(exp(B)) of a small random bivector, Euclidean (not run by validateAll).
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsEuclidean || space.IsDegenerate
                return;
            end
            biv = space.randomBivector(V.rng(space).Generator) * 0.05;
            r = biv.expAsMatrix();
            recovered = space.bivectorFromRotorMatrix(r);
            V.lt(V.fro(r - recovered.expAsMatrix()), space.Tolerances.Geometric);
            V.lt(V.fro(biv.CoefficientsMatrix - recovered.CoefficientsMatrix), space.Tolerances.Geometric * 10);
        end

        function bivectorFromRotorSimilitudeCheck(space)
            %BIVECTORFROMROTORSIMILITUDECHECK bivectorFromRotorSimilitude(exp(B)) recovers B (not run by validateAll).
            V = nuga.validations.QuadraticSpaceValidations;
            biv = space.randomBivector(V.rng(space).Generator) * 0.05;
            recovered = space.bivectorFromRotorSimilitude(biv.exp());
            V.lt(V.fro(biv.CoefficientsMatrix - recovered.CoefficientsMatrix), space.Tolerances.Geometric * 10);
        end

        % ============================================================== 12. eigenspaces
        function getEigenspacesCheck(space)
            %GETEIGENSPACESCHECK Every standard eigenspace of a random matrix has dimension >= 1.
            V = nuga.validations.QuadraticSpaceValidations;
            a = V.rng(space).realMatrix(space.Dimensions, space.Dimensions);
            eigenspaces = space.getStandardEigenspaces(a);
            V.check(isstruct(eigenspaces));
            for k = 1:numel(eigenspaces)
                value = eigenspaces(k).Subspace;
                V.check(~isempty(value) && value.SubspaceDimensions >= 1);
            end
        end

        function getGeneralizedEigenspacesCheck(space)
            %GETGENERALIZEDEIGENSPACESCHECK Every generalized eigenspace of a random matrix has dimension >= 1.
            V = nuga.validations.QuadraticSpaceValidations;
            a = V.rng(space).realMatrix(space.Dimensions, space.Dimensions);
            spaces = space.getGeneralizedEigenspaces(a);
            V.check(isstruct(spaces));
            for k = 1:numel(spaces)
                V.check(spaces(k).Subspace.SubspaceDimensions >= 1);
            end
        end

        % ============================================================== 13. coordinate transform
        function getQuadraticCoordinateTransformCheck(space)
            %GETQUADRATICCOORDINATETRANSFORMCHECK C# check: T'T = M, T diagonal for a diagonal M (C# defect when dense).
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsPositiveDefinite
                return;
            end
            t = space.getMetricCoordinateTransform();
            V.check(~isempty(t));
            eq = space.Tolerances.Equivalence;
            V.lt(V.fro(t' * t - space.MetricMatrix), eq);
            if space.IsDiagonal
                d = space.getMetricMatrixDiagonal();
                for i = 1:space.Dimensions
                    V.lt(abs(t(i, i) - sqrt(d(i))), eq);
                    for j = 1:space.Dimensions
                        if i ~= j
                            V.lt(abs(t(i, j)), eq);
                        end
                    end
                end
            end
        end

        % ============================================================== 14-15. misc properties
        function toGaTextAndLatexNoException(space)
            %TOGATEXTANDLATEXNOEXCEPTION toGaText and toGaLatex of a random vector must not throw.
            V = nuga.validations.QuadraticSpaceValidations;
            v = V.rng(space).realVector(space.Dimensions);
            space.toGaText(v);
            space.toGaLatex(v);
        end

        function isValidAndMatrixItemsCheck(space)
            %ISVALIDANDMATRIXITEMSCHECK isValid() and the item accessors agree with MetricMatrix.
            V = nuga.validations.QuadraticSpaceValidations;
            V.check(space.isValid());
            m = space.MetricMatrix;
            eq = space.Tolerances.Equivalence;
            for i = 1:space.Dimensions
                V.lt(abs(space.metricMatrixDiagonalItem(i) - m(i, i)), eq);
                for j = 1:space.Dimensions
                    V.lt(abs(space.metricMatrixItem(i, j) - m(i, j)), eq);
                end
            end
            if space.IsDiagonal
                for i = 1:space.Dimensions
                    for j = 1:space.Dimensions
                        if i ~= j
                            V.lt(abs(space.metricMatrixItem(i, j)), eq);
                        end
                    end
                end
            end
        end

        function getMetricMatrixAndInverseCheck(space)
            %GETMETRICMATRIXANDINVERSECHECK getMetricMatrix() and getMetricMatrixInverse() match the properties.
            V = nuga.validations.QuadraticSpaceValidations;
            eq = space.Tolerances.Equivalence;
            V.lt(V.fro(space.getMetricMatrix() - space.MetricMatrix), eq);
            if ~space.IsDegenerate
                V.lt(V.fro(space.getMetricMatrixInverse() - space.MetricMatrixInverse), eq);
            end
        end

        function inversePseudoscalarWeightCheck(space)
            %INVERSEPSEUDOSCALARWEIGHTCHECK inversePseudoscalarWeight = (-1)^(n(n-1)/2) / det(M) (when finite).
            V = nuga.validations.QuadraticSpaceValidations;
            weight = space.inversePseudoscalarWeight();
            d = space.MetricMatrixDeterminant;
            value = d(3);
            if value ~= 0.0
                detInv = 1.0 / value;
            else
                detInv = Inf;
            end
            n = space.Dimensions;
            reverseIsNegative = mod(floor(n * (n - 1) / 2), 2) == 1;
            if reverseIsNegative
                expected = -detInv;
            else
                expected = detInv;
            end
            if ~isinf(expected)
                V.lt(abs(weight - expected), space.Tolerances.Equivalence);
            end
        end

        function isSameQuadraticCheck(space)
            %ISSAMEQUADRATICCHECK isSameMetric(space) is true.
            V = nuga.validations.QuadraticSpaceValidations;
            V.check(space.isSameMetric(space));
        end

        function isSimilarityMapCheck(space)
            %ISSIMILARITYMAPCHECK 2I is a similarity map of ratio 4.
            V = nuga.validations.QuadraticSpaceValidations;
            [ok, sigma] = space.isSimilarityMap(2.0 * eye(space.Dimensions));
            V.check(ok);
            V.check(isfinite(sigma));
            V.lt(abs(sigma - 4.0), space.Tolerances.Equivalence);
        end

        % ============================================================== 16. utility & basis subspaces
        function scalarZeroAndVectorZeroCheck(space)
            %SCALARZEROANDVECTORZEROCHECK scalarZero() and vectorZero() have grade 0 and weight 0.
            V = nuga.validations.QuadraticSpaceValidations;
            z = space.Tolerances.Zero;
            sz = space.scalarZero();
            V.checkEqual(sz.SubspaceDimensions, 0);
            V.lt(abs(sz.Weight), z);
            vz = space.vectorZero();
            V.checkEqual(vz.SubspaceDimensions, 0);
            V.lt(abs(vz.Weight), z);
        end

        function basisSubspacesCheck(space)
            %BASISSUBSPACESCHECK basisSubspace and basisSubspaces grades and counts.
            V = nuga.validations.QuadraticSpaceValidations;
            V.checkEqual(space.basisSubspace(1).SubspaceDimensions, 1);
            if space.Dimensions >= 2
                V.checkEqual(space.basisSubspace(1, 2).SubspaceDimensions, 2);
            end
            V.checkEqual(numel(space.basisSubspaces()), 2 ^ space.Dimensions);
            if space.Dimensions >= 2
                list = space.basisSubspaces(2);
                for k = 1:numel(list)
                    V.checkEqual(list{k}.SubspaceDimensions, 2);
                end
            end
        end

        function subspaceFromRowsColumnsEnumerableCheck(space)
            %SUBSPACEFROMROWSCOLUMNSENUMERABLECHECK subspaceFromColumns, subspaceFromRows and subspace(vector list).
            V = nuga.validations.QuadraticSpaceValidations;
            k = min(space.Dimensions, 2);
            matrix = V.rng(space).realMatrix(space.Dimensions, k);
            V.checkEqual(space.subspaceFromColumns(matrix).SubspaceDimensions, k);
            V.checkEqual(space.subspaceFromRows(matrix').SubspaceDimensions, k);
            V.checkEqual(space.subspace(num2cell(matrix, 1)).SubspaceDimensions, k);
        end

        function subspaceFromDictionaryCheck(space)
            %SUBSPACEFROMDICTIONARYCHECK subspaceFromBladeTerms of no terms is the zero scalar.
            V = nuga.validations.QuadraticSpaceValidations;
            sub = space.subspaceFromBladeTerms(struct('Indices', {}, 'Value', {}));
            V.checkEqual(sub.SubspaceDimensions, 0);
            V.lt(abs(sub.Weight), space.Tolerances.Zero);
        end

        % ============================================================== 17. bivectors, multivectors
        function bivectorAndMultivectorCheck(space)
            %BIVECTORANDMULTIVECTORCHECK The bivector factories return objects; 2D / 3D helpers have the right grade.
            V = nuga.validations.QuadraticSpaceValidations;
            V.check(~isempty(space.zeroBivector()));
            rng = V.rng(space);
            u = space.randomVector(rng.Generator).BasisMatrix(:, 1);
            v = space.randomVector(rng.Generator).BasisMatrix(:, 1);
            V.check(~isempty(space.bivectorFromOuterProduct(u, v)));
            sub = space.bivectorSubspace(u, v);
            V.check(~isempty(space.bivectorFromSubspace(sub)));
            V.check(~isempty(space.bivectorFromSubspaceSum({sub, sub})));
            if space.Dimensions == 2
                V.checkEqual(space.bivectorSubspace2d(2.0).SubspaceDimensions, 2);
            end
            if space.Dimensions == 3
                V.checkEqual(space.bivectorSubspace3d(1.0, 2.0, 3.0).SubspaceDimensions, 2);
                V.checkEqual(space.trivector3d(5.0).SubspaceDimensions, 3);
            end
        end

        % ============================================================== 18. random generators
        function randomGeneratorsCheck(space)
            %RANDOMGENERATORSCHECK The random factories return blades of the requested grade.
            V = nuga.validations.QuadraticSpaceValidations;
            g = V.rng(space).Generator;
            V.checkEqual(space.randomScalar(g).SubspaceDimensions, 0);
            V.checkEqual(space.randomVector(g).SubspaceDimensions, 1);
            if space.Dimensions >= 2
                V.checkEqual(space.randomBivectorSubspace(g).SubspaceDimensions, 2);
            end
            if space.Dimensions >= 1
                V.checkEqual(space.randomHyperplane(g).SubspaceDimensions, space.Dimensions - 1);
            end
            k = min(space.Dimensions, 3);
            V.checkEqual(space.randomSubspace(k, g).SubspaceDimensions, k);
        end

        function storageKindIsSymmetric(space)
            %STORAGEKINDISSYMMETRIC MetricMatrixKind is SYMMETRIC.
            V = nuga.validations.QuadraticSpaceValidations;
            V.checkEqual(space.MetricMatrixKind, nuga.QuadraticSpaceMetricMatrixKind.SYMMETRIC);
        end

        function tolerancesIsValid(space)
            %TOLERANCESISVALID The tolerances exist and are valid.
            V = nuga.validations.QuadraticSpaceValidations;
            V.check(~isempty(space.Tolerances) && space.Tolerances.isValid());
        end

        function vectorFromDoubleArrayWorks(space)
            %VECTORFROMDOUBLEARRAYWORKS vector(array), vector(x1, ..., x_{n-1}) and vector().
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            dim = space.Dimensions;
            array = zeros(dim, 1);
            for i = 1:dim
                array(i) = rng.nextDouble();
            end
            sub = space.vector(array);
            nrm = sqrt(sum(array .* array));
            if nrm > space.Tolerances.Zero
                V.checkEqual(sub.SubspaceDimensions, 1);
                V.lt(abs(sub.BasisMatrix(:, 1)' * (array / nrm) - 1.0), space.Tolerances.Equivalence);
            else
                V.checkEqual(sub.SubspaceDimensions, 0);
            end
            if dim >= 2
                coordinates = num2cell(array(1:dim - 1));
                sub2 = space.vector(coordinates{:});
                V.checkEqual(sub2.SubspaceDimensions, 1);
                V.lt(abs(sub2.BasisMatrix(dim, 1)), space.Tolerances.Zero);
            end
            V.checkEqual(space.vector().SubspaceDimensions, 0);
        end

        function basisSubspaceParamsWorks(space)
            %BASISSUBSPACEPARAMSWORKS basisSubspace(1, 3, 4) is e1 ^ e3 ^ e4 (Python indices (0, 2, 3)).
            V = nuga.validations.QuadraticSpaceValidations;
            indices = [1, 3, 4];
            if all(indices <= space.Dimensions)
                sub = space.basisSubspace(indices(1), indices(2), indices(3));
                V.checkEqual(sub.SubspaceDimensions, numel(indices));
                basis = sub.BasisMatrix;
                eq = space.Tolerances.Equivalence;
                for r = 1:space.Dimensions
                    for c = 1:numel(indices)
                        if r == indices(c)
                            V.lt(abs(basis(r, c) - 1.0), eq);
                        else
                            V.lt(abs(basis(r, c)), eq);
                        end
                    end
                end
            end
        end

        function similitudeWithNormalsWorks(space)
            %SIMILITUDEWITHNORMALSWORKS similitude(normals, 1.5) is a similarity of ratio 2.25.
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsPseudoEuclidean
                return;
            end
            normals = V.rng(space).realMatrix(space.Dimensions, min(space.Dimensions, 3));
            sim = space.similitude(normals, 1.5);
            r = sim.getSimilarityMatrix();
            m = space.MetricMatrix;
            V.lt(V.fro(r' * m * r - 2.25 * m), 100 * space.Tolerances.Geometric);
        end

        function derivedPropertiesAreCorrect(space)
            %DERIVEDPROPERTIESARECORRECT IsNonEuclidean, IsNonEuclideanDiagonal and IsNonDiagonal.
            V = nuga.validations.QuadraticSpaceValidations;
            V.checkEqual(space.IsNonEuclidean, ~space.IsEuclidean);
            V.checkEqual(space.IsNonEuclideanDiagonal, space.IsDiagonal && ~space.IsEuclidean);
            V.checkEqual(space.IsNonDiagonal, ~space.IsDiagonal);
        end
    end

    % ================================================================== corrected checks
    methods (Static)
        function correctedQuadraticPropertiesConsistent(space)
            %CORRECTEDQUADRATICPROPERTIESCONSISTENT Minkowski / Galilean read from the diagonal of M in user coordinates.
            %   A non-diagonal M is neither; the other properties stay spectral.
            V = nuga.validations.QuadraticSpaceValidations;
            dim = space.Dimensions;
            tol = space.Tolerances;
            d = V.spectralDiagonal(space);
            V.checkEqual(space.IsNonDiagonal, ~space.IsDiagonal);
            V.checkEqual(space.IsEuclidean, all(abs(d - 1.0) <= tol.Equivalence));
            if dim >= 2 && space.IsDiagonal
                m = diag(double(space.MetricMatrix));
                headOnes = all(abs(m(1:end - 1) - 1.0) <= tol.Equivalence);
                V.checkEqual(space.IsMinkowski, headOnes && abs(m(end) + 1.0) <= tol.Equivalence);
                V.checkEqual(space.IsGalilean, headOnes && abs(m(end)) <= tol.Equivalence);
            else
                V.check(~space.IsMinkowski);
                V.check(~space.IsGalilean);
            end
            V.checkEqual(space.IsPositiveDefinite, all(d > tol.Zero));
            V.checkEqual(space.IsDegenerate, any(abs(d) <= tol.Rank));
            V.checkEqual(space.IsNonEuclidean, ~space.IsEuclidean);
            V.checkEqual(space.IsNonEuclideanDiagonal, space.IsDiagonal && ~space.IsEuclidean);
        end

        function correctedMetricMatrixDeterminantCorrect(space)
            %CORRECTEDMETRICMATRIXDETERMINANTCORRECT The log|det| comparison is made only for a non-singular metric.
            V = nuga.validations.QuadraticSpaceValidations;
            tol = space.Tolerances;
            d = space.MetricMatrixDeterminant;
            logAbs = d(2);
            value = d(3);
            expected = det(space.MetricMatrix);
            V.lt(abs(value - expected), tol.Equivalence);
            if value ~= 0.0
                valueInverse = 1.0 / value;
            else
                valueInverse = Inf;
            end
            if abs(expected) > tol.Zero
                V.lt(abs(valueInverse - 1.0 / expected), 10000 * tol.Equivalence);
                V.lt(abs(logAbs - log(abs(expected))), tol.Equivalence);
            else
                V.check(isinf(valueInverse));
            end
        end

        function correctedIsMetricIsometryCheck(space)
            %CORRECTEDISMETRICISOMETRYCHECK A rotor matrix is a metric isometry; 1.5 R and a rectangular frame are not.
            V = nuga.validations.QuadraticSpaceValidations;
            rng = V.rng(space);
            n = space.Dimensions;
            if space.IsDegenerate
                space.isMetricIsometry(rng.realMatrix(n, 2));   % must not throw
                return;
            end
            r = V.expOfScaled(space.randomBivector(rng.Generator), 0.1);
            V.check(space.isMetricIsometry(r), 'a rotor matrix must be a metric isometry');
            V.check(~space.isMetricIsometry(1.5 * r), 'a scaled rotor matrix is not an isometry');
            V.check(~space.isMetricIsometry(r(:, 1:max(1, n - 1))), 'a rectangular frame is not an isometry');
        end

        function correctedAlignBasesCheck(space)
            %CORRECTEDALIGNBASESCHECK alignBases returns [aligned, S] with aligned = S*source and S an n x n metric isometry.
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsPseudoEuclidean
                return;
            end
            rng = V.rng(space);
            geo = space.Tolerances.Geometric;
            k = min(space.Dimensions, 3);
            source = V.expOfScaled(space.randomBivector(rng.Generator), 1.5);
            source = source(:, 1:k);
            r = V.expOfScaled(space.randomBivector(rng.Generator), 0.1);
            target = r * source;
            [aligned, sMap] = space.alignBases(source, target);
            n = space.Dimensions;
            V.checkEqual(size(aligned), [n, k]);
            V.checkEqual(size(sMap), [n, n]);
            V.lt(V.fro(aligned - target), 10000 * geo, 'aligned basis must reproduce the target');
            V.lt(V.fro(sMap * source - aligned), 1000 * geo, sprintf('aligned must equal S%ssource', char(183)));
            m = double(space.MetricMatrix);
            V.lt(V.fro(sMap' * m * sMap - m), 1000 * geo, 'S must be a metric isometry');
        end

        function correctedEstimateSimilarityScaleCheck(space)
            %CORRECTEDESTIMATESIMILARITYSCALECHECK estimateSimilarityScale returns s; estimateSimilarityScaleSquared s^2.
            V = nuga.validations.QuadraticSpaceValidations;
            scale = 1.5;
            sm = scale * eye(space.Dimensions);
            m = double(space.MetricMatrix);
            if space.IsDegenerate && all(abs(m(:)) <= 1e-8)      % np.allclose(M, 0)
                return;
            end
            V.lt(abs(space.estimateSimilarityScale(sm) - scale), space.Tolerances.Geometric);
            V.lt(abs(space.estimateSimilarityScaleSquared(sm) - scale * scale), space.Tolerances.Geometric);
        end

        function correctedGetQuadraticCoordinateTransformCheck(space)
            %CORRECTEDGETQUADRATICCOORDINATETRANSFORMCHECK Only T'T = M; the diagonal check needs a diagonal M and T.
            V = nuga.validations.QuadraticSpaceValidations;
            if ~space.IsPositiveDefinite
                return;
            end
            t = space.getMetricCoordinateTransform();
            V.check(~isempty(t));
            eq = space.Tolerances.Equivalence;
            V.lt(V.fro(t' * t - space.MetricMatrix), eq);
            t = double(t);
            if space.IsDiagonal && V.fro(t - diag(diag(t))) <= eq
                d = space.getMetricMatrixDiagonal();
                for i = 1:space.Dimensions
                    V.lt(abs(abs(t(i, i)) - sqrt(d(i))), eq);
                end
            end
        end
    end

    % ================================================================== lists, spaces, driver
    methods (Static)
        function list = ALL_VALIDATIONS()
            %ALL_VALIDATIONS The checks of the C# ValidateAll, in order (1 x 55 cell of @(space) handles).
            names = nuga.validations.QuadraticSpaceValidations.allValidationNames();
            list = cellfun(@(n) str2func(['nuga.validations.QuadraticSpaceValidations.' n]), names, ...
                'UniformOutput', false);
        end

        function list = CORRECTED_VALIDATIONS()
            %CORRECTED_VALIDATIONS ALL_VALIDATIONS with the six C# defects replaced by their corrected twins.
            names = nuga.validations.QuadraticSpaceValidations.allValidationNames();
            corrections = nuga.validations.QuadraticSpaceValidations.corrections();
            for k = 1:numel(names)
                if isKey(corrections, names{k})
                    names{k} = corrections(names{k});
                end
            end
            list = cellfun(@(n) str2func(['nuga.validations.QuadraticSpaceValidations.' n]), names, ...
                'UniformOutput', false);
        end

        function list = EXTRA_VALIDATIONS()
            %EXTRA_VALIDATIONS Ported checks that are commented out of the C# ValidateAll.
            list = {@nuga.validations.QuadraticSpaceValidations.bivectorSubspaceFromRotorMatrixRoundtrip, ...
                @nuga.validations.QuadraticSpaceValidations.bivectorFromRotorMatrixRoundtrip, ...
                @nuga.validations.QuadraticSpaceValidations.bivectorFromRotorSimilitudeCheck};
        end

        function defects = KNOWN_CSHARP_DEFECTS()
            %KNOWN_CSHARP_DEFECTS Checks whose C# assertions contradict the C# library itself (they fail in C# too).
            %   Struct array with fields Check (MATLAB check name), Predicate (@(spaceName) logical) and
            %   Reason; validateAll reports these as known rather than unexpected failures.
            defects = struct('Check', {}, 'Predicate', {}, 'Reason', {});
            defects(end + 1) = struct('Check', 'estimateSimilarityScaleCheck', 'Predicate', @(name) true, ...
                'Reason', ['the check expects s' char(178) ' but EstimateSimilarityScale returns s ' ...
                '(EstimateSimilarityScaleSquared returns s' char(178) ')']);
            defects(end + 1) = struct('Check', 'alignBasesCheck', 'Predicate', @(name) true, ...
                'Reason', ['the check reads AlignBases'' second result as reflection normals, but it is the ' ...
                'similitude matrix S with aligned = S' char(183) 'source']);
            defects(end + 1) = struct('Check', 'isMetricIsometryCheck', 'Predicate', @(name) true, ...
                'Reason', ['the check passes an n' char(215) 'k frame with k < n, and IsMetricIsometry returns ' ...
                'false for any non-square matrix']);
            defects(end + 1) = struct('Check', 'quadraticPropertiesConsistent', ...
                'Predicate', @(name) any(strcmp(name, {'Dense Minkowski', 'Dense Galilean'})), ...
                'Reason', ['the check infers Minkowski/Galilean from the spectrum, while the library reads the ' ...
                'diagonal pattern of M in user coordinates, which a dense frame does not have']);
            defects(end + 1) = struct('Check', 'getQuadraticCoordinateTransformCheck', ...
                'Predicate', @(name) strcmp(name, 'Dense Euclidean'), ...
                'Reason', ['the check assumes a diagonal M has a diagonal coordinate transform, but for a ' ...
                'rotated identity metric the transform is the rotation Q' char(7488)]);
            defects(end + 1) = struct('Check', 'metricMatrixDeterminantCorrect', ...
                'Predicate', @(name) any(strcmp(name, {'Dense Galilean', 'Dense Degenerate'})), ...
                'Reason', ['for a singular metric the check compares log|det| = ' char(8722) char(8734) ...
                ' with the log of a rounding-noise determinant whenever that noise happens to be positive']);
        end

        function reason = knownDefect(spaceName, checkName)
            %KNOWNDEFECT The reason of a known C# check defect for this space and check, or [] (None).
            reason = [];
            defects = nuga.validations.QuadraticSpaceValidations.KNOWN_CSHARP_DEFECTS();
            k = find(strcmp({defects.Check}, checkName), 1);
            if ~isempty(k) && defects(k).Predicate(spaceName)
                reason = defects(k).Reason;
            end
        end

        function configs = getSpaces(maxDim, seed)
            %GETSPACES The C# test spaces and their dense forms: struct array (Name, Space).
            %   getSpaces(maxDim = 11, seed = 0): Euclidean n >= 2, Minkowski n >= 4, Galilean n >= 3,
            %   Random Positive n >= 2, Random Indefinite n >= 4, Degenerate n >= 3 (diagonal), then
            %   "Dense <name>" = each space in a random orthogonal frame.
            if nargin < 1 || isempty(maxDim), maxDim = 11; end
            if nargin < 2 || isempty(seed), seed = 0; end
            shared = nuga.validations.CsRandom(seed);
            S = 'nuga.SylvesterQuadraticSpace';
            configs = struct('Name', {}, 'Space', {});
            for n = 2:maxDim
                configs(end + 1) = struct('Name', 'Euclidean', 'Space', feval([S '.euclidean'], n)); %#ok<AGROW>
            end
            for n = 4:maxDim
                configs(end + 1) = struct('Name', 'Minkowski', 'Space', feval([S '.minkowski'], n)); %#ok<AGROW>
            end
            for n = 3:maxDim
                configs(end + 1) = struct('Name', 'Galilean', 'Space', feval([S '.galilean'], n)); %#ok<AGROW>
            end
            for n = 2:maxDim
                d = zeros(n, 1);
                for i = 1:n
                    d(i) = 1.0 + 0.5 * shared.nextDouble();
                end
                configs(end + 1) = struct('Name', 'Random Positive', 'Space', feval([S '.diagonal'], d)); %#ok<AGROW>
            end
            for n = 4:maxDim
                d = zeros(n, 1);
                for i = 1:n
                    d(i) = shared.nextDouble() * 2 - 1;
                end
                configs(end + 1) = struct('Name', 'Random Indefinite', 'Space', feval([S '.diagonal'], d)); %#ok<AGROW>
            end
            for n = 3:maxDim
                d = ones(n, 1);
                d(1) = 0.0;
                configs(end + 1) = struct('Name', 'Degenerate', 'Space', feval([S '.diagonal'], d)); %#ok<AGROW>
            end
            dense = struct('Name', {}, 'Space', {});
            for k = 1:numel(configs)
                space = configs(k).Space;
                dense(end + 1) = struct('Name', ['Dense ' configs(k).Name], ...
                    'Space', space.toSylvesterSpace(shared.orthogonalMatrix(space.Dimensions))); %#ok<AGROW>
            end
            configs = [configs, dense];
        end

        function failures = validateAll(maxDim, seed, out, stopOnFailure, validations)
            %VALIDATEALL Run every validation on every space.
            %   validateAll(maxDim = 11, seed = 0, out = print, stopOnFailure = true,
            %   validations = ALL_VALIDATIONS()). Returns a struct array (Space, Dim, Check, Error,
            %   KnownReason) with one entry per failure; KnownReason is set for the C# check defects
            %   of KNOWN_CSHARP_DEFECTS ([] otherwise). With stopOnFailure the first unexpected
            %   failure is rethrown (C# stops at any failure).
            V = nuga.validations.QuadraticSpaceValidations;
            if nargin < 1 || isempty(maxDim), maxDim = 11; end
            if nargin < 2 || isempty(seed), seed = 0; end
            if nargin < 3 || isempty(out), out = @(s) fprintf('%s\n', s); end
            if nargin < 4 || isempty(stopOnFailure), stopOnFailure = true; end
            if nargin < 5 || isempty(validations), validations = V.ALL_VALIDATIONS(); end
            out('Starting QuadraticSpace validations...');
            failures = struct('Space', {}, 'Dim', {}, 'Check', {}, 'Error', {}, 'KnownReason', {});
            configs = V.getSpaces(maxDim, seed);
            for c = 1:numel(configs)
                name = configs(c).Name;
                space = configs(c).Space;
                out(sprintf('Validating %s space (dim=%d)', name, space.Dimensions));
                unexpected = 0;
                for k = 1:numel(validations)
                    validation = validations{k};
                    checkName = V.shortName(validation);
                    try
                        validation(space);
                    catch ME
                        reason = V.knownDefect(name, checkName);
                        failures(end + 1) = struct('Space', name, 'Dim', space.Dimensions, 'Check', checkName, ...
                            'Error', sprintf('%s: %s', nuga.validations.CrossRepCommon.exceptionTypeName(ME), ...
                            ME.message), 'KnownReason', reason); %#ok<AGROW>
                        if isempty(reason)
                            unexpected = unexpected + 1;
                            out(sprintf('  %s validation FAILED in %s: %s', name, checkName, ME.message));
                            if stopOnFailure
                                rethrow(ME);
                            end
                        end
                    end
                end
                if ~unexpected
                    out(sprintf('  %s validation passed (apart from known C# check defects).', name));
                end
            end
            nUnexpected = sum(arrayfun(@(f) isempty(f.KnownReason), failures));
            if ~nUnexpected
                out('All DiagonalQuadraticSpace validations passed.');
            else
                out(sprintf('%d unexpected validation failures.', nUnexpected));
            end
            out('----------------------------------------------');
            out('');
        end
    end

    methods (Static, Hidden)
        function names = allValidationNames()
            %ALLVALIDATIONNAMES The MATLAB names of ALL_VALIDATIONS, in the C# order.
            names = {'quadraticPropertiesConsistent', 'metricMatrixIsConsistent', 'metricMatrixInverseCorrect', ...
                'metricMatrixDeterminantCorrect', 'innerProductMatchesFormula', 'normSquaredMatchesInnerProduct', ...
                'distanceSquaredMatchesFormula', 'distanceAndNormRelations', 'isNullVectorCorrect', ...
                'basisVectorCorrect', 'basisColumnVectorsCorrect', 'concatenateBasesCorrect', ...
                'getQuadraticWeightedVectorMatchesMultiplication', ...
                'getQuadraticWeightedColumnsMatchesMultiplication', 'getQuadraticGramMatrixMatchesFormula', ...
                'getReciprocalFrameProperty', 'isMetricIsometryCheck', 'alignBasesCheck', 'isIsometryMapCheck', ...
                'isAntiIsometryMapCheck', 'getSimilarityMapRatioCheck', 'estimateSimilarityScaleCheck', ...
                'getOptimalFrameRotationMatrixCheck', 'getOptimalSubspaceRotationMatrixCheck', ...
                'getOptimalFrameRotationMatrixViaNewtonCheck', 'scalarAndPseudoscalarCorrect', ...
                'subspaceAndVectorCorrect', 'hyperplaneFromEuclideanNormalCorrect', ...
                'bivectorSubspaceFromMatrixCorrect', 'similitudeFromBivectorMatrixCheck', ...
                'similitudeFromIsometryMatrixCheck', 'similitudeFromSimilarityMatrixCheck', ...
                'similitudeFromBivectorCheck', 'identitySimilitudeCheck', 'getEigenspacesCheck', ...
                'getGeneralizedEigenspacesCheck', 'getQuadraticCoordinateTransformCheck', ...
                'toGaTextAndLatexNoException', 'isValidAndMatrixItemsCheck', 'getMetricMatrixAndInverseCheck', ...
                'inversePseudoscalarWeightCheck', 'isSameQuadraticCheck', 'isSimilarityMapCheck', ...
                'scalarZeroAndVectorZeroCheck', 'basisSubspacesCheck', 'subspaceFromRowsColumnsEnumerableCheck', ...
                'subspaceFromDictionaryCheck', 'bivectorAndMultivectorCheck', 'randomGeneratorsCheck', ...
                'storageKindIsSymmetric', 'tolerancesIsValid', 'vectorFromDoubleArrayWorks', ...
                'basisSubspaceParamsWorks', 'similitudeWithNormalsWorks', 'derivedPropertiesAreCorrect'};
        end

        function m = corrections()
            %CORRECTIONS Check name -> name of its corrected twin (Python _CORRECTIONS).
            m = containers.Map( ...
                {'quadraticPropertiesConsistent', 'metricMatrixDeterminantCorrect', 'isMetricIsometryCheck', ...
                'alignBasesCheck', 'estimateSimilarityScaleCheck', 'getQuadraticCoordinateTransformCheck'}, ...
                {'correctedQuadraticPropertiesConsistent', 'correctedMetricMatrixDeterminantCorrect', ...
                'correctedIsMetricIsometryCheck', 'correctedAlignBasesCheck', ...
                'correctedEstimateSimilarityScaleCheck', 'correctedGetQuadraticCoordinateTransformCheck'});
        end

        function name = shortName(fh)
            %SHORTNAME The check name of a function handle (Python validation.__name__).
            name = func2str(fh);
            name = name(find(name == '.', 1, 'last') + 1:end);
        end
    end
end
