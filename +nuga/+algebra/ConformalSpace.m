classdef ConformalSpace
    %CONFORMALSPACE Conformal model of an n-dimensional Euclidean space on sparse multivectors.
    %   cga = nuga.algebra.ConformalSpace(n) uses the metric e1^2 = -1, e2^2 = +1, and the
    %   Euclidean basis vectors e3, e4, ... With the origin o = (e1 - e2)/2 and infinity
    %   inf = e1 + e2, o . inf = -1:
    %
    %     point       P = x + x^2/2 inf + o, a null vector with P . Q = -|p - q|^2 / 2
    %     sphere      S = c + (c^2 - r^2)/2 inf + o
    %     hyperplane  H = n + d inf
    %
    %   These are IPNS elements: X . P = 0 for the points on them. OPNS elements (X ^ P = 0) are
    %   outer products of points, and of inf for flats. toOpns and toIpns convert between the
    %   two by duality.
    %
    %   point, sphere, hyperplane, euclideanBlade and the decoders accept matrices: each column
    %   gives one element, all in one Multivector.
    %
    %   The package nuga.geometry has larger models of conformal geometry on top of the quadratic
    %   spaces, with encoders and decoders for all kinds of blades. They use other coordinate
    %   orders, (x, e+, e-) or (e_o, e_inf, x).
    %
    %   Example: the circle through three points of a plane
    %     cga = nuga.algebra.ConformalSpace(2);
    %     S = cga.toIpns(cga.roundThrough([1 0 -1; 0 1 0]));
    %     cga.center(S), cga.radius(S)               % [0; 0] and 1
    %
    %   See also nuga.geometry.CanonicalCGaGeometricSpace, nuga.algebra.GeometricAlgebra.

    properties (SetAccess = private)
        EuclideanDimension      % n
        Dimension               % n + 2
        Algebra                 % GeometricAlgebra.conformal()
        Origin                  % the point o at the origin
        Infinity                % the vector inf
    end

    methods
        function obj = ConformalSpace(n)
            %CONFORMALSPACE ConformalSpace(n).
            if n < 0 || n + 2 > nuga.algebra.Basis.MAX_DIMENSION
                error('nuga:ValueError', 'The dimension must be from 0 to 62.');
            end
            obj.EuclideanDimension = n;
            obj.Dimension = n + 2;
            obj.Algebra = nuga.algebra.GeometricAlgebra.conformal();
            obj.Origin = obj.Algebra.vector(0.5, -0.5);
            obj.Infinity = obj.Algebra.vector(1.0, 1.0);
        end

        % ------------------------------------------------------------------- encoders

        function X = euclideanBlade(obj, blade)
            %EUCLIDEANBLADE Euclidean vectors (columns) or a multivector, moved from e1, e2, ... to e3, e4, ...
            if ~isa(blade, 'nuga.algebra.Multivector')
                x = obj.coordinates(blade);
                X = obj.Algebra.vectors([zeros(2, size(x, 2)); x]);
                return;
            end
            if blade.SpanDimension > obj.EuclideanDimension
                error('nuga:ValueError', 'The blade uses more basis vectors than the Euclidean space has.');
            end
            X = obj.Algebra.multivector(bitshift(blade.Blades, 2), blade.Values);
        end

        function P = point(obj, position)
            %POINT x + x^2/2 inf + o for each column x.
            P = obj.sphere(position, 0.0);
        end

        function S = sphere(obj, center, squaredRadius)
            %SPHERE IPNS spheres; a negative squaredRadius gives an imaginary sphere.
            c = obj.coordinates(center);
            s = sum(c .^ 2, 1) - reshape(squaredRadius, 1, []);
            if size(c, 2) < numel(s), c = c(:, ones(1, numel(s))); end
            S = obj.Algebra.vectors([0.5 * (s + 1.0); 0.5 * (s - 1.0); c]);
        end

        function H = hyperplane(obj, normal, distance)
            %HYPERPLANE IPNS hyperplanes n + d inf of the points with n . x = d.
            n = obj.coordinates(normal);
            d = reshape(double(distance), 1, []);
            if size(n, 2) < numel(d), n = n(:, ones(1, numel(d))); end
            if numel(d) < size(n, 2), d = d(ones(1, size(n, 2))); end
            H = obj.Algebra.vectors([d; d; n]);
        end

        function X = roundThrough(obj, points)
            %ROUNDTHROUGH OPNS round P1 ^ ... ^ Pk (a point pair, circle, sphere, ...) through the columns of a matrix.
            %   It is computed as P1 ^ (P2 - P1) ^ ... with the differences of the coordinates taken
            %   before they are squared. That keeps the accuracy for points that are close to each
            %   other and far from the origin.
            x = obj.checkedPoints(points);
            d = x(:, 2:end) - x(:, 1);
            s = 0.5 * sum(d .* (x(:, 2:end) + x(:, 1)), 1);
            X = obj.Algebra.outerProduct(nuga.algebra.Multivector.stack( ...
                {obj.point(x(:, 1)), obj.Algebra.vectors([s; s; d])}));
        end

        function X = flatThrough(obj, points)
            %FLATTHROUGH OPNS flat P1 ^ ... ^ Pk ^ inf (a line, plane, ...) through the columns of a matrix.
            x = obj.checkedPoints(points);
            X = obj.Algebra.outerProduct(nuga.algebra.Multivector.stack( ...
                {obj.Origin + obj.euclideanBlade(x(:, 1)), obj.euclideanBlade(x(:, 2:end) - x(:, 1)), obj.Infinity}));
        end

        function X = flat(obj, position, directionBlade)
            %FLAT OPNS flat P ^ E ^ inf through a point, with the direction of a Euclidean blade.
            point = obj.Origin + obj.euclideanBlade(position);
            X = point.op(obj.euclideanBlade(directionBlade)).op(obj.Infinity);
        end

        function X = direction(obj, directionBlade)
            %DIRECTION OPNS direction E ^ inf.
            X = obj.euclideanBlade(directionBlade).op(obj.Infinity);
        end

        function X = toOpns(obj, ipns)
            %TOOPNS X . I, the OPNS form of an IPNS element.
            X = ipns.undual(obj.Dimension);
        end

        function X = toIpns(obj, opns)
            %TOIPNS X . I^-1, the IPNS form of an OPNS element.
            X = opns.dual(obj.Dimension);
        end

        % ------------------------------------------------------------------- decoders

        function w = weight(~, X)
            %WEIGHT -inf . X, the coefficient of the origin in a vector.
            w = X.coefficient(1) - X.coefficient(2);
        end

        function c = center(obj, X)
            %CENTER Positions of points or centres of IPNS spheres (n x N), whatever their weight.
            c = obj.euclideanPart(X) ./ obj.nonzeroWeight(X);
        end

        function x = position(obj, X)
            %POSITION The same as center.
            x = obj.center(X);
        end

        function r2 = squaredRadius(obj, S)
            %SQUAREDRADIUS Squared radius of an IPNS sphere, negative for an imaginary one.
            %   S . S = w^2 r^2. The squares of the coordinates on e1 and e2 grow like |c|^4 and
            %   nearly cancel, so their difference is used in the form (S1 - S2)(S1 + S2), w = S1 - S2.
            w = obj.nonzeroWeight(S);
            r2 = (sum(obj.euclideanPart(S) .^ 2, 1) ./ w - (S.coefficient(1) + S.coefficient(2))) ./ w;
        end

        function r = radius(obj, S)
            %RADIUS sqrt(|squaredRadius|) of an IPNS sphere.
            r = sqrt(abs(obj.squaredRadius(S)));
        end

        function n = normal(obj, H)
            %NORMAL Normal n of an IPNS hyperplane n + d inf.
            n = obj.euclideanPart(H);
        end

        function d = distanceFromOrigin(obj, H)
            %DISTANCEFROMORIGIN Signed distance d / |n| of an IPNS hyperplane.
            d = 0.5 * (H.coefficient(1) + H.coefficient(2)) ./ sqrt(sum(obj.normal(H) .^ 2, 1));
        end

        function d2 = squaredDistance(obj, P, Q)
            %SQUAREDDISTANCE -2 P . Q for points of any weight.
            d2 = -2.0 * P.sp(Q) ./ (obj.nonzeroWeight(P) .* obj.nonzeroWeight(Q));
        end
    end

    methods (Hidden)
        function x = coordinates(obj, x)
            %COORDINATES Columns of Euclidean coordinates, filled up with zeros.
            n = obj.EuclideanDimension;
            if isa(x, 'nuga.algebra.Multivector')
                if ~x.isKVector(1)
                    error('nuga:ValueError', 'A vector is required.');
                end
                x = x.toVector(n);
                return;
            end
            x = double(x);
            if isrow(x) && n > 1, x = x.'; end
            if size(x, 1) > n || ~ismatrix(x)
                error('nuga:ValueError', 'At most %d coordinates are possible.', n);
            end
            x(end + 1:n, :) = 0.0;
        end

        function x = checkedPoints(obj, points)
            %CHECKEDPOINTS Coordinates of 1 ... n + 1 points.
            x = obj.coordinates(points);
            if size(x, 2) < 1 || size(x, 2) > obj.EuclideanDimension + 1
                error('nuga:ValueError', 'Wrong number of points.');
            end
        end

        function x = euclideanPart(obj, X)
            %EUCLIDEANPART The coordinates on e3, e4, ...
            x = X.toVector(obj.Dimension);
            x = x(3:end, :);
        end

        function w = nonzeroWeight(obj, X)
            %NONZEROWEIGHT The weight, or an error when it is zero.
            w = obj.weight(X);
            if any(w == 0.0)
                error('nuga:ValueError', 'The element has the weight zero, so it has no finite position.');
            end
        end
    end
end
