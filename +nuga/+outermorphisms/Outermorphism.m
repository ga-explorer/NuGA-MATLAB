classdef Outermorphism < handle
    %OUTERMORPHISM The extension f(a ^ b) = f(a) ^ f(b) of a linear map x -> A x between two quadratic spaces.
    %   f = nuga.outermorphisms.Outermorphism(inputSpace, outputSpace, A)
    %   f = nuga.outermorphisms.Outermorphism.fromMatrix(inputSpace, A, outputSpace)
    %
    %   A has one row for each dimension of the output space and one column for each dimension of the input space. The object
    %   cannot be changed. The factories return a nuga.outermorphisms.OperatorOutermorphism if both spaces are the same.
    %
    %   Factories (static)
    %     fromMatrix fromImages fromFrames identity scaling coordinateSelection coordinateEmbedding fromSimilitude fromBivector
    %     hyperplaneReflection hyperplaneProjection subspaceProjection subspaceRejection subspaceReflection
    %     changeOfCoordinates subspaceEmbedding directSum mean randomWithSingularValues
    %   Images
    %     f.map(x), f * x        a vector, a matrix of column vectors, a subspace, a bivector, a multivector or a tangent
    %     mapVector mapColumnVectors mapSubspace mapBivector mapMultivector mapHyperplaneNormal mapDualSubspace pullBack
    %   Operations
    %     g * f                  the map "first f, then g"
    %     f \ y, solve(y)        the x with f(x) = y, for an invertible map
    %     solveLeastSquares      the shortest x for which f(x) is as near as possible to y
    %     f.', f'                transpose (without a metric) and adjoint (with the metrics)
    %     inverse inverseTranspose inverseAdjoint adjugate compoundMatrix kernel image restrict interpolate
    %   Numbers
    %     determinant signAndLogDeterminant volumeFactor norm conditionNumber distanceToIsometry getSimilarityFactor
    %   Decompositions
    %     singularValueDecomposition polarDecomposition lowRankApproximation pseudoinverse
    %   Tests
    %     classify isAutomorphism isSimilitude isIsometry isSimilarity isRotation isOrientationPreserving isScaling isIdentity isZero
    %     toSimilitude tryToSimilitude nearestSimilitude
    %
    %   A blade whose image has a smaller dimension maps to the zero blade. If A has full column rank, no blade maps to zero.
    %
    %   nuga.algebra.Outermorphism is another class, for multivectors of one algebra.
    %
    %   Example
    %     world = nuga.CanonicalQuadraticSpace.galilean(4);
    %     image = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     f = nuga.outermorphisms.Outermorphism.fromMatrix(world, [800 0 320 0; 0 800 240 0; 0 0 1 0], image);
    %     line = f * world.subspace([1 0; 0 1; 5 5; 1 1]);     % the image of the line through (1, 0, 5) and (0, 1, 5)
    %
    %   See also nuga.outermorphisms.OperatorOutermorphism, nuga.outermorphisms.OuterDerivation,
    %   nuga.outermorphisms.OutermorphismSvd, nuga.outermorphisms.PolarDecomposition, nuga.geometry.PGaProjectiveMap.

    properties (SetAccess = private)
        InputSpace
        OutputSpace
        Matrix              % the m x n matrix A
    end

    properties (Dependent)
        Rank                % the number of singular values above the rank tolerance times the largest one
        IsInjective         % true if only 0 maps to 0
        IsSurjective        % true if the images fill the output space
        IsInvertible
    end

    properties (SetAccess = private, Hidden)
        KnownInverse = []   % the inverse matrix if a factory knows it; the map then counts as invertible
    end

    properties (Access = private, Transient)
        SvdCache = []
        MetricSvdCache = []
        SameMetricCache = []
        IsometryCache = []
        SimilarityCache = []
        DeterminantCache = []
        FactorsCache = []
    end

    properties (Constant, Hidden)
        MAX_COMPOUND_ENTRIES = 4000000
    end

    methods
        function obj = Outermorphism(inputSpace, outputSpace, matrix, inverse)
            %OUTERMORPHISM Outermorphism(inputSpace, outputSpace, matrix, inverse). The inverse matrix is optional.
            if nargin == 0, return; end
            a = full(double(matrix));
            if ~isequal(size(a), [outputSpace.Dimensions, inputSpace.Dimensions])
                error('nuga:ValueError', ['The matrix needs the size %dx%d, one row for each output dimension and one column for ' ...
                    'each input dimension.'], outputSpace.Dimensions, inputSpace.Dimensions);
            end
            if ~all(isfinite(a(:))), error('nuga:ValueError', 'The matrix must be finite.'); end
            if nargin > 3 && ~isempty(inverse)
                if size(a, 1) ~= size(a, 2) || ~isequal(size(inverse), size(a))
                    error('nuga:ValueError', 'Only a square matrix has an inverse, and the inverse has the same size.');
                end
                obj.KnownInverse = double(inverse);
            end
            obj.InputSpace = inputSpace;
            obj.OutputSpace = outputSpace;
            obj.Matrix = a;
        end

        % ------------------------------------------------------------- properties

        function r = get.Rank(obj)
            if ~isempty(obj.KnownInverse), r = size(obj.Matrix, 2); return; end
            [~, s] = obj.fullSvd();
            r = sum(s > obj.InputSpace.Tolerances.Rank * s(1));
        end

        function tf = get.IsInjective(obj), tf = obj.Rank == size(obj.Matrix, 2); end
        function tf = get.IsSurjective(obj), tf = obj.Rank == size(obj.Matrix, 1); end
        function tf = get.IsInvertible(obj), tf = size(obj.Matrix, 1) == size(obj.Matrix, 2) && obj.IsInjective; end

        function s = kernel(obj)
            %KERNEL The subspace of the input space that maps to 0, with weight 1. It is the scalar 1 if there is none.
            r = obj.Rank;
            if r == size(obj.Matrix, 2), s = obj.InputSpace.scalar(1.0); return; end
            [~, ~, V] = obj.fullSvd();
            s = obj.InputSpace.subspace(V(:, r + 1:end), 1.0, true);
        end

        function s = image(obj)
            %IMAGE The subspace of all images, with weight 1. It is the scalar 1 for the zero map.
            r = obj.Rank;
            if r == 0, s = obj.OutputSpace.scalar(1.0); return; end
            U = obj.fullSvd();
            s = obj.OutputSpace.subspace(U(:, 1:r), 1.0, true);
        end

        % --------------------------------------------------------- classification

        function tf = isIsometry(obj)
            %ISISOMETRY True if the map keeps all inner products, A' M_out A = M_in. The matrix need not be square.
            if isempty(obj.IsometryCache), obj.IsometryCache = ~isempty(obj.similaritySquare(1.0)); end
            tf = obj.IsometryCache;
        end

        function s = getSimilarityFactor(obj)
            %GETSIMILARITYFACTOR The number s > 0 for which A / s keeps all inner products, or [].
            if isempty(obj.SimilarityCache)
                square = obj.similaritySquare([]);
                if isempty(square) || ~(square > 0), square = NaN; end
                obj.SimilarityCache = sqrt(square);
            end
            s = obj.SimilarityCache;
            if isnan(s), s = []; end
        end

        function tf = isSimilarity(obj)
            %ISSIMILARITY True if the map keeps all inner products up to a common positive factor. The spaces can be different.
            tf = ~isempty(obj.getSimilarityFactor());
        end

        function tf = isAutomorphism(obj)
            %ISAUTOMORPHISM True if the map is invertible and both spaces have the same metric matrix.
            %   This is an automorphism of the vector space. isSimilitude and isIsometry also test the inner products.
            tf = obj.hasSameMetric() && obj.IsInvertible;
        end

        function tf = isSimilitude(obj)
            %ISSIMILITUDE True if there is a similitude with the same matrix, so that toSimilitude works.
            tf = obj.hasSameMetric() && obj.isSimilarity() && obj.IsInvertible;
        end

        function tf = isRotation(obj)
            %ISROTATION True for an isometry of a space with the determinant 1: a product of an even number of reflections.
            tf = obj.hasSameMetric() && obj.isIsometry() && obj.isOrientationPreserving();
        end

        function tf = isOrientationPreserving(obj)
            %ISORIENTATIONPRESERVING True if the determinant is positive. Both spaces need the same dimension.
            tf = obj.IsInvertible && obj.signAndLogDeterminant() > 0;
        end

        function tf = isZero(obj)
            %ISZERO True if every vector maps to 0.
            tf = ~any(obj.Matrix(:));
        end

        function tf = isScaling(obj)
            %ISSCALING True if the map is x -> c x between spaces with the same metric matrix.
            tf = obj.hasSameMetric() && obj.isMultipleOfIdentity(trace(obj.Matrix) / size(obj.Matrix, 1));
        end

        function tf = isIdentity(obj)
            %ISIDENTITY True if the map is x -> x between spaces with the same metric matrix.
            tf = obj.hasSameMetric() && obj.isMultipleOfIdentity(1.0);
        end

        function k = classify(obj)
            %CLASSIFY All properties of the map in one step, as a struct of true and false.
            %   The tests share their results, so this costs little more than one of them. The fields after Identity are for
            %   operators and are false for a map between two spaces.
            k = struct('Zero', obj.isZero(), 'Injective', obj.IsInjective, 'Surjective', obj.IsSurjective, ...
                'Invertible', obj.IsInvertible, 'Automorphism', obj.isAutomorphism(), ...
                'OrientationPreserving', obj.isOrientationPreserving(), 'Similarity', obj.isSimilarity(), ...
                'Isometry', obj.isIsometry(), 'Similitude', obj.isSimilitude(), 'Rotation', obj.isRotation(), ...
                'Scaling', obj.isScaling(), 'Identity', obj.isIdentity(), 'Projection', false, 'OrthogonalProjection', false, ...
                'Involution', false, 'SelfAdjoint', false, 'SkewAdjoint', false, 'Normal', false);
        end

        function s = tryToSimilitude(obj)
            %TRYTOSIMILITUDE The similitude of the input space with the same matrix, or [] if there is none.
            %   Both spaces need the same metric matrix, but not the same class.
            s = [];
            if ~obj.isSimilitude(), return; end
            try
                s = obj.InputSpace.similitudeFromSimilarityMatrix(obj.Matrix);
            catch problem
                if ~nuga.filtering.Support.isDomainError(problem), rethrow(problem); end
            end
        end

        function s = toSimilitude(obj)
            %TOSIMILITUDE The similitude of the input space with the same matrix. It is an error if there is none.
            s = obj.tryToSimilitude();
            if isempty(s)
                error('nuga:ValueError', 'The map is not a similitude. Use nearestSimilitude for an approximation.');
            end
        end

        function s = nearestSimilitude(obj)
            %NEARESTSIMILITUDE The similitude s R with the smallest error sum |f(e_i) - s R e_i|^2 over an orthonormal basis.
            %   It is a reflection or rotoreflection if the determinant is negative. Both spaces need the same positive definite
            %   metric.
            nuga.outermorphisms.Outermorphism.requireSameMetric(obj.InputSpace, obj.OutputSpace);
            polar = obj.polarDecomposition();
            factor = polar.Stretch.trace() / size(obj.Matrix, 1);
            if ~(factor > 0), error('nuga:ValueError', 'The zero map has no nearest similitude.'); end
            s = obj.InputSpace.similitudeFromIsometryMatrix(polar.Isometry.Matrix, factor);
        end

        % ----------------------------------------------------------- determinants

        function d = determinant(obj)
            %DETERMINANT The number with f(I) = det(f) I' for the pseudoscalars I and I' of the coordinates of both spaces.
            data = obj.determinantData();
            d = data.Value;
        end

        function [s, logAbs] = signAndLogDeterminant(obj)
            %SIGNANDLOGDETERMINANT The sign of the determinant and the logarithm of its absolute value, which cannot overflow.
            data = obj.determinantData();
            s = data.Sign; logAbs = data.LogAbs;
        end

        function g = adjugate(obj)
            %ADJUGATE The map with the matrix adj(A), where A adj(A) = det(A). It also exists for a singular map.
            %   Its transpose maps the coefficients of a hyperplane, up to a factor, as inverseTranspose does.
            T = @nuga.outermorphisms.Outermorphism.timesPowerOf2;
            obj.requireSquare();
            [b, r, c] = nuga.outermorphisms.Outermorphism.equilibrated(obj.Matrix);
            b = T(nuga.calculus.MatrixFunctions.adjugateAndDeterminant(b), sum(r) + sum(c) - c.' - r.');
            g = nuga.outermorphisms.Outermorphism.create(obj.OutputSpace, obj.InputSpace, b);
        end

        function v = volumeFactor(obj, subspace)
            %VOLUMEFACTOR The factor of the metric volume in a subspace: a length for a vector, an area for a 2-blade, and so on.
            %   Without a subspace it is the factor of the whole input space. The subspace must not be null.
            if nargin < 2, subspace = obj.InputSpace.pseudoscalar(1.0); end
            obj.checkInput(subspace.BaseSpace);
            if subspace.isZero() || subspace.isNull()
                error('nuga:ValueError', 'The subspace has no volume, because it is zero or null.');
            end
            v = obj.mapSubspace(subspace).magnitude() / subspace.magnitude();
        end

        % --------------------------------------------------------- decompositions

        function d = singularValueDecomposition(obj)
            %SINGULARVALUEDECOMPOSITION The principal directions and stretches, a nuga.outermorphisms.OutermorphismSvd.
            %   Both metrics must be positive definite.
            if isempty(obj.MetricSvdCache), obj.MetricSvdCache = nuga.outermorphisms.OutermorphismSvd(obj); end
            d = obj.MetricSvdCache;
        end

        function p = polarDecomposition(obj)
            %POLARDECOMPOSITION The parts f = isometry * stretch, a nuga.outermorphisms.PolarDecomposition.
            %   It exists for every map between spaces with positive definite metrics. For other metrics it needs an invertible
            %   map, and it need not exist, which is an error.
            p = nuga.outermorphisms.PolarDecomposition.of(obj);
        end

        function s = norm(obj)
            %NORM The largest factor by which the map stretches a vector. Both metrics must be positive definite.
            d = obj.singularValueDecomposition();
            s = d.SingularValues(1);
        end

        function c = conditionNumber(obj, grade)
            %CONDITIONNUMBER The largest factor for the volume of a k-blade divided by the smallest one.
            %   The grade is 1 if it is not given: the largest stretch divided by the smallest one. It is Inf if a k-blade maps to 0.
            if nargin < 2, grade = 1; end
            c = obj.singularValueDecomposition().conditionNumber(grade);
        end

        function d = distanceToIsometry(obj)
            %DISTANCETOISOMETRY sqrt(sum(log(s) .^ 2)) for the stretches s: the size of the logarithm of the stretch (Hencky strain).
            %   It is 0 for an isometry, and a map and its inverse have the same distance. It is Inf if a vector maps to 0. Both
            %   metrics must be positive definite.
            svd = obj.singularValueDecomposition();
            d = Inf;
            if svd.Rank == size(obj.Matrix, 2), d = norm(log(svd.SingularValues)); end
        end

        function g = lowRankApproximation(obj, rank)
            %LOWRANKAPPROXIMATION The nearest map whose image has at most rank dimensions, for positive definite metrics.
            g = obj.singularValueDecomposition().truncate(rank);
        end

        function g = pseudoinverse(obj, rank)
            %PSEUDOINVERSE The map that takes y to the shortest x for which f(x) is as near as possible to y.
            %   g = f.pseudoinverse(rank) keeps only the largest stretches, which suppresses noise. Lengths are those of the two
            %   metrics, so a metric can hold the weights of measurements. The metrics must be positive definite, except for an
            %   invertible map, whose inverse this is.
            if nargin < 2, rank = []; end
            if isempty(rank) && obj.IsInvertible
                g = obj.inverse();
            else
                g = obj.singularValueDecomposition().pseudoinverse(rank);
            end
        end

        function x = solve(obj, y)
            %SOLVE The vector x with f(x) = y, for an invertible map. y can have several columns.
            %   This is more accurate than inverse and keeps its factorization for the next vector. f \ y is the same.
            y = obj.columnsOf(y);
            if ~obj.IsInvertible, error('nuga:ValueError', 'The map is not invertible. Use solveLeastSquares.'); end
            if ~isempty(obj.KnownInverse), x = obj.KnownInverse * y; return; end
            if isempty(obj.FactorsCache)
                [b, r, c] = nuga.outermorphisms.Outermorphism.equilibrated(obj.Matrix);
                [L, U, p] = lu(b, 'vector');
                obj.FactorsCache = {L, U, p, r, c};
            end
            [L, U, p, r, c] = obj.FactorsCache{:};
            scaled = nuga.outermorphisms.Outermorphism.timesPowerOf2(y, -r);
            lower.LT = true; upper.UT = true;
            x = linsolve(U, linsolve(L, scaled(p, :), lower), upper);
            x = nuga.outermorphisms.Outermorphism.timesPowerOf2(x, -c.');
        end

        function x = mldivide(obj, y)
            %MLDIVIDE f \ y is solve(y).
            x = obj.solve(y);
        end

        function x = solveLeastSquares(obj, y)
            %SOLVELEASTSQUARES The shortest x for which f(x) is as near as possible to y. y can have several columns.
            %   Lengths are those of the two metrics, as in pseudoinverse, so the output metric can hold the weights of measurements.
            if obj.IsInvertible, x = obj.solve(y); return; end
            x = obj.singularValueDecomposition().solve(obj.columnsOf(y));
        end

        function g = restrict(obj, inputSubspace, outputSubspace)
            %RESTRICT The map limited to a subspace, in coordinates of the subspace.
            %   g = f.restrict(inputSubspace, outputSubspace). Either one can be []. The spaces of the result are the small spaces
            %   of subspaceEmbedding. With an output subspace the images are projected on it, so it must not be null.
            E = @nuga.outermorphisms.Outermorphism.subspaceEmbedding;
            g = obj;
            if ~isempty(inputSubspace), g = obj.compose(E(inputSubspace)); end
            if nargin < 3 || isempty(outputSubspace), return; end
            if outputSubspace.isNull()
                error('nuga:ValueError', 'The subspace is null (its metric is degenerate), so it defines no projection.');
            end
            embedding = E(outputSubspace);
            g = embedding.adjoint().compose(g);
        end

        function g = interpolate(obj, other, t)
            %INTERPOLATE The map f exp(t log(f^-1 g)), which is f at t = 0 and g at t = 1. Both maps must be invertible.
            %   It is an error if f^-1 g has no real logarithm, for example if the determinants have different signs.
            g = obj.compose(obj.inverse().compose(other).fractionalPower(t));
        end

        % -------------------------------------------------------- maps of objects

        function y = map(obj, x)
            %MAP The image of a vector, a matrix of column vectors, a subspace, a bivector, a multivector or a tangent.
            if isnumeric(x)
                if isvector(x) && numel(x) == size(obj.Matrix, 2), y = obj.mapVector(x); else, y = obj.mapColumnVectors(x); end
            elseif isa(x, 'nuga.calculus.VectorTangent')
                y = obj.mapVector(x);
            elseif isa(x, 'nuga.GrassmannSubspace') || isa(x, 'nuga.calculus.SubspaceTangent')
                y = obj.mapSubspace(x);
            elseif isa(x, 'nuga.QuadraticBivector') || isa(x, 'nuga.calculus.BivectorTangent')
                y = obj.mapBivector(x);
            elseif isa(x, 'nuga.algebra.Multivector')
                y = obj.mapMultivector(x);
            else
                error('nuga:TypeError', 'An outermorphism cannot map an object of the class %s.', class(x));
            end
        end

        function y = mapVector(obj, x)
            %MAPVECTOR A x, also for a nuga.calculus.VectorTangent.
            if isa(x, 'nuga.calculus.VectorTangent')
                obj.checkInput(x.Space);
                y = nuga.calculus.VectorTangent(obj.OutputSpace, obj.Matrix * x.Value, obj.Matrix * x.Rates);
            else
                y = obj.Matrix * nuga.kernels.Utils.asVector(x, size(obj.Matrix, 2));
            end
        end

        function Y = mapColumnVectors(obj, X)
            %MAPCOLUMNVECTORS The images of the columns of a matrix.
            if size(X, 1) ~= size(obj.Matrix, 2)
                error('nuga:ValueError', 'Expected column vectors of %d numbers.', size(obj.Matrix, 2));
            end
            Y = obj.Matrix * double(X);
        end

        function y = mapSubspace(obj, x)
            %MAPSUBSPACE The image of a blade, with its weight and orientation, also for a nuga.calculus.SubspaceTangent.
            value = x;
            if isa(x, 'nuga.calculus.SubspaceTangent'), value = x.Value; end
            obj.checkInput(value.BaseSpace);
            A = obj.Matrix;
            % Lengths up to this number are rounding errors of a map that loses a dimension.
            smallest = 0.0;
            if ~obj.IsInjective, smallest = obj.InputSpace.Tolerances.Rank * norm(A, 'fro'); end
            y = nuga.outermorphisms.Outermorphism.bladeImage(obj.OutputSpace, A, value.BasisMatrix, value.Weight, smallest);
            if isa(x, 'nuga.calculus.SubspaceTangent')
                y = nuga.calculus.SubspaceTangent.fromFrame(y, value.Weight, A * value.BasisMatrix, ...
                    nuga.calculus.MatrixFunctions.pages(@(d) A * d, x.BasisRates), x.WeightRates);
            end
        end

        function y = mapBivector(obj, x)
            %MAPBIVECTOR The bivector with the coefficients A C A', also for a nuga.calculus.BivectorTangent.
            value = x;
            if isa(x, 'nuga.calculus.BivectorTangent'), value = x.Value; end
            obj.checkInput(value.BaseSpace);
            A = obj.Matrix;
            image = @(C) nuga.calculus.MatrixFunctions.skewPart(A * C * A.');
            y = obj.OutputSpace.bivectorFromCoefficientsMatrix(image(value.CoefficientsMatrix));
            if isa(x, 'nuga.calculus.BivectorTangent')
                y = nuga.calculus.BivectorTangent(y, nuga.calculus.MatrixFunctions.pages(image, x.Rates));
            end
        end

        function Y = mapMultivector(obj, X)
            %MAPMULTIVECTOR The image of the columns of a multivector of GeometricAlgebra.fromSpace(InputSpace).
            %   The result belongs to the algebra of the output space.
            nuga.algebra.Convert.checkMetric(X, obj.InputSpace);
            algebra = nuga.algebra.GeometricAlgebra.fromSpace(obj.OutputSpace);
            images = nuga.algebra.Outermorphism(algebra, obj.Matrix).bladeImages(X.Blades);
            Y = nuga.algebra.Multivector(algebra, images.Blades, images.Values * X.Values);
        end

        function y = mapHyperplaneNormal(obj, normal)
            %MAPHYPERPLANENORMAL The normal of the image of a hyperplane. See inverseAdjoint.
            y = obj.inverseAdjoint().mapVector(normal);
        end

        function y = mapDualSubspace(obj, dualBlade)
            %MAPDUALSUBSPACE The dual blade of the image of a subspace that is given by its dual blade (IPNS). See inverseAdjoint.
            y = obj.inverseAdjoint().mapSubspace(dualBlade);
        end

        function y = pullBack(obj, subspace)
            %PULLBACK The subspace of all x whose image lies in a given subspace of the output space.
            %   For a camera the result is the line of sight of an image point, or the plane of an image line. It contains the
            %   kernel of the map. As a blade it is linear in the given one, and for a square matrix it is det(A) f^-1(B). It is the
            %   zero blade if the image of the map and the subspace together do not span the output space. No metric is used.
            if ~nuga.outermorphisms.Outermorphism.sameMetric(obj.OutputSpace, subspace.BaseSpace)
                error('nuga:ValueError', 'The object must belong to the output space.');
            end
            y = obj.transpose().mapSubspace(subspace.hodgeDual());
            if y.isZero(), y = obj.InputSpace.scalarZero(); else, y = y.hodgeUndual(); end
        end

        % ------------------------------------------------------------- operations

        function h = compose(obj, first)
            %COMPOSE The map "first the map first, then this one".
            if ~nuga.outermorphisms.Outermorphism.sameMetric(obj.InputSpace, first.OutputSpace)
                error('nuga:ValueError', 'The output space of the first map must be the input space of the second one.');
            end
            inverse = [];
            if ~isempty(obj.KnownInverse) && ~isempty(first.KnownInverse), inverse = first.KnownInverse * obj.KnownInverse; end
            h = nuga.outermorphisms.Outermorphism.create(first.InputSpace, obj.OutputSpace, obj.Matrix * first.Matrix, inverse);
        end

        function y = mtimes(f, x)
            %MTIMES g * f is the composition "first f, then g", and f * x is the image of an object.
            if ~isa(f, 'nuga.outermorphisms.Outermorphism')
                error('nuga:TypeError', 'The left factor must be an outermorphism.');
            end
            if isa(x, 'nuga.outermorphisms.Outermorphism'), y = f.compose(x); else, y = f.map(x); end
        end

        function g = inverse(obj)
            %INVERSE The inverse map. It is an error if there is none.
            if ~obj.IsInvertible, error('nuga:ValueError', 'The map is not invertible.'); end
            b = obj.KnownInverse;
            if isempty(b)
                [b, r, c] = nuga.outermorphisms.Outermorphism.equilibrated(obj.Matrix);
                b = nuga.outermorphisms.Outermorphism.timesPowerOf2(inv(b), -c.' - r.');
            end
            g = nuga.outermorphisms.Outermorphism.create(obj.OutputSpace, obj.InputSpace, b, obj.Matrix);
        end

        function g = transpose(obj)
            %TRANSPOSE The map with the matrix A.', without a metric. See adjoint for the map that depends on the metrics.
            g = nuga.outermorphisms.Outermorphism.create(obj.OutputSpace, obj.InputSpace, obj.Matrix.', obj.KnownInverse.');
        end

        function g = adjoint(obj)
            %ADJOINT The map g with f(X).Y = X.g(Y) for all blades. Its matrix is inv(M_in) * A.' * M_out.
            %   It is an error if the metric of the input space is degenerate, as in PGA. transpose exists in every metric.
            matrix = nuga.outermorphisms.Outermorphism.adjointMatrix(obj.InputSpace, obj.OutputSpace, obj.Matrix);
            inverse = [];
            if ~isempty(obj.KnownInverse) && ~obj.OutputSpace.IsDegenerate
                inverse = nuga.outermorphisms.Outermorphism.adjointMatrix(obj.OutputSpace, obj.InputSpace, obj.KnownInverse);
            end
            g = nuga.outermorphisms.Outermorphism.create(obj.OutputSpace, obj.InputSpace, matrix, inverse);
        end

        function g = ctranspose(obj), g = obj.adjoint(); end

        function g = inverseTranspose(obj)
            %INVERSETRANSPOSE The map with the matrix inv(A).', which maps the coefficients p of a hyperplane p.' * x = 0.
            %   The vectors of PGA are such coefficients, so this is the map of planes, lines and points in PGA if A maps
            %   homogeneous points.
            g = obj.inverse().transpose();
        end

        function g = inverseAdjoint(obj)
            %INVERSEADJOINT The inverse of the adjoint, which maps normals of hyperplanes and dual (IPNS) blades.
            %   The metric of the output space must not be degenerate. For an isometry this is the map itself.
            g = obj.inverse().adjoint();
        end

        function C = compoundMatrix(obj, grade)
            %COMPOUNDMATRIX The matrix of the map on k-vectors. The basis blades are in the order of ascending bit masks.
            [m, n] = size(obj.Matrix);
            if grade < 0, error('nuga:ValueError', 'The grade must not be negative.'); end
            count = @(d) round(prod((d - grade + 1:d) ./ (1:grade)));
            rows = 0; columns = 0;
            if grade <= m, rows = count(m); end
            if grade <= n, columns = count(n); end
            if rows * columns > obj.MAX_COMPOUND_ENTRIES, error('nuga:ValueError', 'The compound matrix is too large.'); end
            C = zeros(rows, columns);
            if isempty(C), return; end
            algebra = nuga.algebra.GeometricAlgebra.euclidean(max(m, n));
            Y = nuga.algebra.Outermorphism(algebra, obj.Matrix).bladeImages(nuga.algebra.Basis.bladesOfGrade(n, grade));
            [found, row] = ismember(Y.Blades, nuga.algebra.Basis.bladesOfGrade(m, grade));
            C(row(found), :) = Y.Values(found, :);
        end

        function s = toString(obj)
            %TOSTRING The classes and the dimensions of the spaces.
            s = sprintf('%s(%s(%d) -> %s(%d))', class(obj), class(obj.InputSpace), size(obj.Matrix, 2), class(obj.OutputSpace), size(obj.Matrix, 1));
        end

        function disp(obj)
            %DISP The text of toString and the matrix.
            if ~isscalar(obj) || isempty(obj.InputSpace), fprintf('  %s array or object without data\n', class(obj)); return; end
            fprintf('  %s\n', obj.toString());
            disp(obj.Matrix);
        end
    end

    methods (Access = protected)
        function tf = isNear(obj, difference, size)
            %ISNEAR True if a matrix is only a rounding error of matrices of the given size.
            tf = norm(difference, 'fro') <= obj.InputSpace.Tolerances.Geometric * size;
        end
    end

    methods (Access = private)
        function [U, s, V] = fullSvd(obj)
            if isempty(obj.SvdCache)
                [U, s, V] = nuga.filtering.Support.fullSvd(obj.Matrix);
                obj.SvdCache = {U, s, V};
            end
            [U, s, V] = obj.SvdCache{:};
        end

        function tf = hasSameMetric(obj)
            if isempty(obj.SameMetricCache)
                obj.SameMetricCache = nuga.outermorphisms.Outermorphism.sameMetric(obj.InputSpace, obj.OutputSpace);
            end
            tf = obj.SameMetricCache;
        end

        function square = similaritySquare(obj, square)
            %SIMILARITYSQUARE The number c with A' M_out A = c M_in, or []. With a number only this one is tested.
            A = obj.Matrix;
            expected = double(obj.InputSpace.MetricMatrix);
            gram = A.' * obj.OutputSpace.getMetricWeightedColumnVectors(A);
            lengths = nuga.kernels.Utils.columnNorms(A);
            sizes = obj.OutputSpace.MetricEntryScale * (lengths.' * lengths);
            if isempty(square)
                % Weights that make the rounding errors of all entries equal.
                w = zeros(size(sizes));
                used = sizes > 0 & expected ~= 0;
                w(used) = 1 ./ sizes(used);
                total = sum(sum((w .* expected) .^ 2));
                square = 0;
                if total > 0, square = sum(sum((w .* gram) .* (w .* expected))) / total; end
            end
            bound = obj.InputSpace.MetricCheckTolerance * max(abs(square * expected), sizes);
            if ~all(all(abs(gram - square * expected) <= bound)), square = []; end
        end

        function tf = isMultipleOfIdentity(obj, factor)
            A = obj.Matrix;
            tf = obj.isNear(A - factor * eye(size(A, 1)), max(abs(factor), max(abs(A(:)))));
        end

        function y = columnsOf(obj, y)
            %COLUMNSOF Output vectors as columns. A single vector can also be a row.
            m = size(obj.Matrix, 1);
            if size(y, 1) ~= m && isrow(y), y = y.'; end
            if size(y, 1) ~= m, error('nuga:ValueError', 'Expected vectors of the length %d.', m); end
            y = double(y);
        end

        function requireSquare(obj)
            if size(obj.Matrix, 1) ~= size(obj.Matrix, 2)
                error('nuga:ValueError', 'Only a map between spaces of the same dimension has a determinant.');
            end
        end

        function d = determinantData(obj)
            obj.requireSquare();
            if isempty(obj.DeterminantCache)
                [b, r, c] = nuga.outermorphisms.Outermorphism.equilibrated(obj.Matrix);
                d = nuga.GrassmannSubspace.determinantData(b);
                obj.DeterminantCache = nuga.kernels.DeterminantData(d.Mantissa, d.Exponent + sum(r) + sum(c));
            end
            d = obj.DeterminantCache;
        end

        function checkInput(obj, space)
            if ~nuga.outermorphisms.Outermorphism.sameMetric(obj.InputSpace, space)
                error('nuga:ValueError', 'The object must belong to the input space.');
            end
        end
    end

    methods (Static)
        function f = fromMatrix(inputSpace, matrix, outputSpace)
            %FROMMATRIX The map with a given matrix. Without an output space it maps the space to itself.
            if nargin < 3, outputSpace = []; end
            f = nuga.outermorphisms.Outermorphism.create(inputSpace, outputSpace, matrix);
        end

        function f = fromImages(inputSpace, images, outputSpace)
            %FROMIMAGES The map that takes the basis vector i to images{i}, for a cell array of vectors.
            if nargin < 3, outputSpace = []; end
            images = cellfun(@(v) v(:), reshape(images, 1, []), 'UniformOutput', false);
            f = nuga.outermorphisms.Outermorphism.create(inputSpace, outputSpace, [images{:}]);
        end

        function f = fromFrames(inputSpace, inputFrame, outputFrame, outputSpace)
            %FROMFRAMES The map that takes the columns of one matrix to those of another one, in the sense of least squares.
            %   If the input vectors do not span the space, the directions orthogonal to them (Euclidean) map to 0.
            if nargin < 4, outputSpace = []; end
            if size(inputFrame, 2) ~= size(outputFrame, 2)
                error('nuga:ValueError', 'The two frames need the same number of vectors.');
            end
            matrix = outputFrame * nuga.kernels.Utils.pinv(inputFrame, inputSpace.Tolerances.Rank);
            f = nuga.outermorphisms.Outermorphism.create(inputSpace, outputSpace, matrix);
        end

        function f = identity(space, outputSpace)
            %IDENTITY The identity, also between two space classes with the same metric matrix.
            if nargin < 2, outputSpace = []; end
            f = nuga.outermorphisms.Outermorphism.scaling(space, 1.0, outputSpace);
        end

        function f = scaling(space, factor, outputSpace)
            %SCALING x -> factor * x. A blade of grade k is multiplied by factor^k.
            if nargin < 3, outputSpace = []; end
            nuga.outermorphisms.Outermorphism.requireSameMetric(space, outputSpace);
            one = eye(space.Dimensions);
            inverse = [];
            if factor ~= 0, inverse = one / factor; end
            f = nuga.outermorphisms.Outermorphism.create(space, outputSpace, factor * one, inverse);
        end

        function f = coordinateSelection(inputSpace, indices, outputSpace)
            %COORDINATESELECTION The output coordinate i is the input coordinate indices(i).
            m = outputSpace.Dimensions; n = inputSpace.Dimensions;
            nuga.outermorphisms.Outermorphism.checkIndices(indices, m, n);
            a = zeros(m, n);
            a(sub2ind([m, n], 1:m, reshape(indices, 1, []))) = 1;
            f = nuga.outermorphisms.Outermorphism.create(inputSpace, outputSpace, a);
        end

        function f = coordinateEmbedding(inputSpace, indices, outputSpace)
            %COORDINATEEMBEDDING The input coordinate i becomes the output coordinate indices(i). The other ones are 0.
            m = outputSpace.Dimensions; n = inputSpace.Dimensions;
            nuga.outermorphisms.Outermorphism.checkIndices(indices, n, m);
            if numel(unique(indices)) ~= n
                error('nuga:ValueError', 'Expected a different index for each input dimension.');
            end
            a = zeros(m, n);
            a(sub2ind([m, n], reshape(indices, 1, []), 1:n)) = 1;
            f = nuga.outermorphisms.Outermorphism.create(inputSpace, outputSpace, a);
        end

        function f = fromSimilitude(similitude, outputSpace)
            %FROMSIMILITUDE The similarity matrix of a similitude as an outermorphism.
            if nargin < 2, outputSpace = []; end
            space = similitude.BaseSpace;
            nuga.outermorphisms.Outermorphism.requireSameMetric(space, outputSpace);
            inverse = [];
            if similitude.ScalingFactor ~= 0, inverse = similitude.getInverse().getSimilarityMatrix(); end
            f = nuga.outermorphisms.Outermorphism.create(space, outputSpace, similitude.getSimilarityMatrix(), inverse);
        end

        function f = fromBivector(bivector)
            %FROMBIVECTOR The skew-adjoint operator x -> B.x of a bivector.
            %   nuga.outermorphisms.OuterDerivation has the rotation that it generates.
            f = nuga.outermorphisms.Outermorphism.create(bivector.BaseSpace, [], bivector.GeneratorMatrix);
        end

        function f = subspaceEmbedding(subspace)
            %SUBSPACEEMBEDDING An isometry from a small nuga.CanonicalQuadraticSpace whose image is a given subspace.
            %   The small space has the dimension and the signature of the subspace, and its pseudoscalar maps to a positive
            %   multiple of the blade. In a positive definite subspace the matrix is Q inv(L).' for the stored basis Q and the
            %   Cholesky factor L of Q.' * M * Q.
            space = subspace.BaseSpace; Q = subspace.BasisMatrix; k = size(Q, 2);
            if k == 0, error('nuga:ValueError', 'A scalar spans no subspace.'); end
            G = Q.' * space.getMetricWeightedColumnVectors(Q);
            G = 0.5 * (G + G.');
            smallest = space.Tolerances.Rank * space.MetricEntryScale;
            [values, V] = nuga.kernels.Utils.eigh(G);
            if values(1) > smallest
                eta = ones(k, 1);
                basis = Q / chol(G);
            else
                s = sign(values);
                s(abs(values) <= smallest) = 0;
                order = [find(s > 0); find(s < 0); find(s == 0)];
                eta = s(order);
                units = sqrt(abs(values(order)));
                units(eta == 0) = 1;
                V = V(:, order);
                if det(V) < 0, V(:, end) = -V(:, end); end
                basis = Q * (V ./ units.');
            end
            if subspace.Weight < 0, basis(:, end) = -basis(:, end); end
            f = nuga.outermorphisms.Outermorphism(nuga.CanonicalQuadraticSpace.canonical(eta), space, basis);
        end

        function f = directSum(maps, inputSpace, outputSpace)
            %DIRECTSUM The map (x1, x2, ...) -> (f1(x1), f2(x2), ...) of a cell array of maps.
            %   Its matrix has the matrices of the maps as blocks, and the spaces must have their metrics as blocks. Without
            %   spaces, all maps must be between Euclidean spaces.
            if nargin < 2, inputSpace = []; end
            if nargin < 3, outputSpace = []; end
            if isempty(maps), error('nuga:ValueError', 'Expected at least one map.'); end
            get = @(f) cellfun(f, reshape(maps, 1, []), 'UniformOutput', false);
            blocks = @nuga.filtering.Support.blocks;
            matrices = get(@(f) f.Matrix);
            inverses = get(@(f) f.KnownInverse);
            inverse = [];
            if ~any(cellfun(@isempty, inverses)), inverse = blocks(inverses{:}); end
            f = nuga.outermorphisms.Outermorphism.create(join(inputSpace, get(@(f) f.InputSpace)), ...
                join(outputSpace, get(@(f) f.OutputSpace)), blocks(matrices{:}), inverse);

            function space = join(space, parts)
                %JOIN The given space if it fits, or the Euclidean one.
                if isempty(space)
                    if ~all(cellfun(@(p) isa(p, 'nuga.EuclideanQuadraticSpace'), parts))
                        error('nuga:ValueError', 'The direct sum needs the two spaces if a space is not Euclidean.');
                    end
                    space = nuga.EuclideanQuadraticSpace.euclidean(sum(cellfun(@(p) p.Dimensions, parts)));
                    return;
                end
                metrics = cellfun(@(p) double(p.MetricMatrix), parts, 'UniformOutput', false);
                expected = blocks(metrics{:});
                M = double(space.MetricMatrix);
                if ~isequal(size(M), size(expected)) || ...
                        ~all(all(abs(M - expected) <= space.Tolerances.Equivalence * space.MetricEntryScale))
                    error('nuga:ValueError', 'The metric of the space must consist of the metrics of the maps.');
                end
            end
        end

        function f = hyperplaneReflection(space, normal, outputSpace)
            %HYPERPLANEREFLECTION The reflection x - 2 (x.n)/(n.n) n in the hyperplane with the normal n.
            if nargin < 3, outputSpace = []; end
            f = nuga.outermorphisms.Outermorphism.subtractNormal(space, normal, 2.0, outputSpace);
        end

        function f = hyperplaneProjection(space, normal, outputSpace)
            %HYPERPLANEPROJECTION The projection x - (x.n)/(n.n) n on the hyperplane with the normal n.
            if nargin < 3, outputSpace = []; end
            f = nuga.outermorphisms.Outermorphism.subtractNormal(space, normal, 1.0, outputSpace);
        end

        function f = subspaceProjection(subspace, outputSpace)
            %SUBSPACEPROJECTION The metric projection P on a subspace that is not null.
            if nargin < 2, outputSpace = []; end
            f = nuga.outermorphisms.Outermorphism.ofSubspace(subspace, outputSpace, 1.0, 0.0);
        end

        function f = subspaceRejection(subspace, outputSpace)
            %SUBSPACEREJECTION The rejection 1 - P from a subspace that is not null.
            if nargin < 2, outputSpace = []; end
            f = nuga.outermorphisms.Outermorphism.ofSubspace(subspace, outputSpace, -1.0, 1.0);
        end

        function f = subspaceReflection(subspace, outputSpace)
            %SUBSPACEREFLECTION The reflection 2 P - 1 in a subspace that is not null. It keeps the vectors of the subspace.
            if nargin < 2, outputSpace = []; end
            f = nuga.outermorphisms.Outermorphism.ofSubspace(subspace, outputSpace, 2.0, -1.0);
        end

        function f = randomWithSingularValues(inputSpace, singularValues, outputSpace)
            %RANDOMWITHSINGULARVALUES A random map with given stretches between spaces with positive definite metrics.
            %   There is one number for each dimension of the smaller space. Two orthonormal frames are drawn with randn.
            if nargin < 3, outputSpace = []; end
            target = outputSpace;
            if isempty(target), target = inputSpace; end
            s = double(singularValues(:));
            if numel(s) ~= min(inputSpace.Dimensions, target.Dimensions) || ~all(s >= 0 & isfinite(s))
                error('nuga:ValueError', 'Expected one non-negative number for each dimension of the smaller space.');
            end
            to = nuga.outermorphisms.Outermorphism.orthonormalCoordinates(inputSpace);
            [~, back] = nuga.outermorphisms.Outermorphism.orthonormalCoordinates(target);
            [U, ~] = qr(randn(target.Dimensions, numel(s)), 0);
            [V, ~] = qr(randn(inputSpace.Dimensions, numel(s)), 0);
            f = nuga.outermorphisms.Outermorphism.create(inputSpace, outputSpace, back * (U .* s.') * (V.' * to));
        end

        function f = mean(maps, weights)
            %MEAN The mean of a cell array of invertible maps between the same two spaces.
            %   f = nuga.outermorphisms.Outermorphism.mean({f1, f2, ...}, weights)
            %
            %   It is the map m for which the weighted sum of the logarithms of m^-1 f_i is 0. For two maps it is the interpolation
            %   at the relative weight of the second one. The mean of isometries is an isometry, the one of similitudes is a
            %   similitude, and the mean does not depend on the observer. The maps must not be too far apart.
            if nargin < 2, weights = []; end
            f = nuga.outermorphisms.OutermorphismMean.of(maps, weights);
        end

        function f = changeOfCoordinates(inputSpace, outputSpace)
            %CHANGEOFCOORDINATES An isometry between two spaces with the same signature, such as the canonical and the Witt layout.
            %   It goes through the canonical coordinates of both spaces, so it agrees with the converters of nuga.converters.
            if ~isequal(inputSpace.Signature, outputSpace.Signature)
                error('nuga:ValueError', 'The two spaces have different signatures, so there is no isometry between them.');
            end
            [toIn, fromIn] = nuga.outermorphisms.Outermorphism.canonicalCoordinates(inputSpace);
            [toOut, fromOut] = nuga.outermorphisms.Outermorphism.canonicalCoordinates(outputSpace);
            f = nuga.outermorphisms.Outermorphism.create(inputSpace, outputSpace, fromOut * toIn, fromIn * toOut);
        end
    end

    methods (Static, Hidden)
        function f = create(inputSpace, outputSpace, matrix, inverse)
            %CREATE An OperatorOutermorphism if both spaces are the same, else an Outermorphism.
            if nargin < 4, inverse = []; end
            if isempty(outputSpace) || (strcmp(class(inputSpace), class(outputSpace)) ...
                    && nuga.outermorphisms.Outermorphism.sameMetric(inputSpace, outputSpace))
                f = nuga.outermorphisms.OperatorOutermorphism(inputSpace, matrix, inverse);
            else
                f = nuga.outermorphisms.Outermorphism(inputSpace, outputSpace, matrix, inverse);
            end
        end

        function tf = sameMetric(a, b)
            %SAMEMETRIC True if two spaces, possibly of different classes, have the same dimension and metric matrix.
            tf = false;
            if a.Dimensions ~= b.Dimensions || ~isa(a, 'nuga.QuadraticSpaceBase') || ~isa(b, 'nuga.QuadraticSpaceBase'), return; end
            A = double(a.MetricMatrix); B = double(b.MetricMatrix);
            tf = max(abs(A(:) - B(:))) <= a.Tolerances.Equivalence * max(max(abs(A(:))), max(abs(B(:))));
        end

        function requireSameMetric(inputSpace, outputSpace)
            %REQUIRESAMEMETRIC Error unless the spaces have the same metric matrix. An output space [] is the input space.
            if ~isempty(outputSpace) && ~nuga.outermorphisms.Outermorphism.sameMetric(inputSpace, outputSpace)
                error('nuga:ValueError', 'The two spaces need the same dimension and the same metric matrix.');
            end
        end

        function x = timesPowerOf2(x, e)
            %TIMESPOWEROF2 x .* 2 .^ e in two steps, so that the power cannot overflow alone.
            half = fix(e / 2);
            x = x .* 2 .^ half .* 2 .^ (e - half);
        end

        function [b, r, c] = equilibrated(a)
            %EQUILIBRATED [B, r, c] with a = 2^r B 2^c for the integers r of the rows and c of the columns.
            %   The entries of B are up to 1, whatever the units of the coordinates are.
            [~, r] = log2(max(abs(a), [], 2));
            b = nuga.outermorphisms.Outermorphism.timesPowerOf2(a, -r);
            [~, c] = log2(max(abs(b), [], 1));
            b = nuga.outermorphisms.Outermorphism.timesPowerOf2(b, -c);
        end

        function [T, back] = canonicalCoordinates(space)
            %CANONICALCOORDINATES [T, inv(T)] for coordinates with a diagonal metric: first the entries 1, then -1, then 0.
            T = eye(space.Dimensions); back = T;
            if isa(space, 'nuga.EuclideanQuadraticSpace'), return; end
            canonical = space;
            if ~isa(space, 'nuga.CanonicalQuadraticSpace')
                canonical = space.BaseMetricSpace;
                T = space.mapColumnVectorsToBaseSpace(T);
                back = space.mapColumnVectorsFromBaseSpace(back);
            end
            eta = diag(double(canonical.MetricMatrix));
            order = [find(eta > 0); find(eta < 0); find(eta == 0)];
            T = T(order, :); back = back(:, order);
        end

        function [T, back] = orthonormalCoordinates(space)
            %ORTHONORMALCOORDINATES [T, inv(T)] for coordinates in which the metric is the identity.
            if ~space.IsPositiveDefinite
                error('nuga:ValueError', ['This needs positive definite metrics in both spaces. In PGA it exists for the linear part ' ...
                    'of an affine map.']);
            end
            [T, back] = nuga.outermorphisms.Outermorphism.canonicalCoordinates(space);
        end
    end

    methods (Static, Access = private)
        function checkIndices(indices, count, limit)
            if numel(indices) ~= count, error('nuga:ValueError', 'Expected %d indices.', count); end
            if any(indices < 1 | indices > limit | indices ~= fix(indices))
                error('nuga:IndexError', 'The indices must be integers from 1 to %d.', limit);
            end
        end

        function M = adjointMatrix(inputSpace, outputSpace, matrix)
            if inputSpace.IsDegenerate
                error('nuga:ValueError', ['A map from a space with a degenerate metric has no adjoint. Use transpose, or ' ...
                    'inverseTranspose for the hyperplanes of PGA.']);
            end
            M = double(inputSpace.MetricMatrixInverse) * outputSpace.getMetricWeightedColumnVectors(matrix).';
        end

        function f = subtractNormal(space, normal, factor, outputSpace)
            nuga.outermorphisms.Outermorphism.requireSameMetric(space, outputSpace);
            n = nuga.kernels.Utils.asVector(normal, space.Dimensions);
            largest = max(abs(n));
            if ~(largest > 0 && isfinite(largest)), error('nuga:ValueError', 'Normal vector must be non-zero and finite.'); end
            [~, e] = log2(largest);
            n = nuga.outermorphisms.Outermorphism.timesPowerOf2(n, 1 - e);
            m = space.getMetricWeightedVector(n);
            square = nuga.kernels.Accuracy.compensatedDot(n, m);
            if ~(abs(square) > space.Tolerances.Zero * space.MetricEntryScale * (n.' * n))
                error('nuga:RuntimeError', 'The normal is a null vector, so it defines no reflection or projection.');
            end
            a = eye(numel(n)) - n * ((factor / square) * m(:).');
            inverse = [];
            if factor == 2, inverse = a; end
            f = nuga.outermorphisms.Outermorphism.create(space, outputSpace, a, inverse);
        end

        function f = ofSubspace(subspace, outputSpace, a, b)
            %OFSUBSPACE The operator a P + b for the metric projection P.
            space = subspace.BaseSpace;
            nuga.outermorphisms.Outermorphism.requireSameMetric(space, outputSpace);
            if subspace.isNull()
                error('nuga:RuntimeError', ['The subspace is null (its metric is degenerate), so it defines no projection or ' ...
                    'reflection.']);
            end
            matrix = a * subspace.getProjectionMatrix() + b * eye(space.Dimensions);
            inverse = [];
            if a == 2, inverse = matrix; end
            f = nuga.outermorphisms.Outermorphism.create(space, outputSpace, matrix, inverse);
        end

        function s = bladeImage(space, A, Q, weight, smallest)
            %BLADEIMAGE The blade weight * (A q_1) ^ ... ^ (A q_k) for orthonormal columns q. Lengths up to smallest count as 0.
            k = size(Q, 2);
            if k == 0, s = space.scalar(weight); return; end
            if k > size(A, 1), s = space.scalarZero(); return; end
            if smallest == 0 && k > 1
                sizes = max(abs(A), [], 1);
                if min(sizes) > 0 && 100 * min(sizes) < max(sizes)
                    % The columns of A have very different sizes, so the vectors A q can be nearly parallel to the largest one. A
                    % second basis of the blade with the sizes in it keeps the small ones. Powers of 2 are exact.
                    [~, e] = log2(sizes);
                    scaled = nuga.outermorphisms.Outermorphism.pivotedColumns(2 .^ e.' .* Q);
                    [q, w] = nuga.outermorphisms.Outermorphism.sortedImage(scaled, weight, 0);
                    if ~isempty(q) && isfinite(w) && w ~= 0, Q = q; weight = w; A = A ./ 2 .^ e; end
                end
            end
            mapped = A * Q;
            if ~all(isfinite(mapped(:))), error('nuga:ValueError', 'The image of the blade is not finite.'); end
            [q, w] = nuga.outermorphisms.Outermorphism.sortedImage(mapped, weight, smallest);
            if isempty(q)
                s = space.scalarZero();
            elseif isfinite(w)
                s = space.subspace(q, w, true);
            else
                s = space.subspace(mapped, weight, false);
            end
        end

        function [q, w] = sortedImage(mapped, weight, smallest)
            %SORTEDIMAGE The orthonormal basis and the weight of a frame, or [].
            %   The exact result does not depend on the order of the rows. With the largest rows first, the factorization stays
            %   accurate if the rows have very different sizes.
            [~, order] = sort(-max(abs(mapped), [], 2));
            [sorted, w] = nuga.GrassmannSubspace.orthonormalizeImage(mapped(order, :), weight, smallest);
            q = [];
            if ~isempty(sorted), q(order, :) = sorted; end
        end

        function A = pivotedColumns(A)
            %PIVOTEDCOLUMNS The columns in the order of a factorization with column pivoting.
            %   A column is negated if this keeps the orientation.
            rest = A / max(abs(A(:)));
            for i = 1:size(A, 2)
                [~, j] = max(sum(rest(:, i:end) .^ 2, 1));
                j = i + j - 1;
                if j ~= i
                    A(:, [i, j]) = [A(:, j), -A(:, i)];
                    rest(:, [i, j]) = rest(:, [j, i]);
                end
                size0 = norm(rest(:, i));
                if size0 > 0
                    u = rest(:, i) / size0;
                    rest(:, i:end) = rest(:, i:end) - u * (u.' * rest(:, i:end));
                end
            end
        end
    end
end
