classdef MapSequence < nuga.linalg.DirectedMap
    %MAPSEQUENCE Linear maps of R^n applied one after the other, and factorizations of matrices.
    %   g = nuga.linalg.MapSequence(n, {f1, f2, ...}) applies f1 first. A sequence does not
    %   change: g.then(h) returns a new one.
    %
    %   Factorizations (static)
    %     rotations(R)     a rotation matrix as rotations in mutually orthogonal planes
    %     orthogonal(Q)    an orthogonal matrix as such rotations and at most one reflection
    %     reflections(Q)   an orthogonal matrix as the fewest hyperplane reflections
    %     scalings(A)      any square matrix as directional scalings
    %
    %   The first three use nuga.kernels.OrthogonalMatrixDecomposition and scalings uses the SVD
    %   (or the eigenvectors of a symmetric matrix).
    %
    %   Example
    %     [Q, ~] = qr(randn(5));
    %     g = nuga.linalg.MapSequence.orthogonal(Q);
    %     norm(g.toMatrix() - Q)                                      % about 1e-15
    %     cellfun(@(f) class(f), g.Maps, 'UniformOutput', false)
    %
    %   See also nuga.linalg.PlanarRotation, nuga.linalg.interpolateOrthonormalFrames.

    properties (SetAccess = immutable)
        Maps            % 1 x Count cell array of the maps, in the order of application
    end

    properties (SetAccess = immutable, Hidden)
        SpaceDimension  % the dimension n (public as Dimension)
    end

    properties (Dependent)
        Count           % number of maps
    end

    methods
        function obj = MapSequence(dimension, maps)
            %MAPSEQUENCE MapSequence(n, maps) with a cell array of maps; sequences inside it are flattened.
            if nargin == 0, dimension = 0; end
            if nargin < 2, maps = {}; end
            flat = cell(1, numel(maps));
            for k = 1:numel(maps)
                if maps{k}.Dimension ~= dimension
                    error('nuga:ValueError', 'All maps must act on the same space.');
                end
                if isa(maps{k}, 'nuga.linalg.MapSequence')
                    flat{k} = maps{k}.Maps;
                else
                    flat{k} = maps(k);
                end
            end
            obj.SpaceDimension = dimension;
            obj.Maps = [cell(1, 0), flat{:}];
        end

        function n = get.Count(obj), n = numel(obj.Maps); end

        function X = apply(obj, X)
            %APPLY Map the columns of X.
            for k = 1:numel(obj.Maps)
                X = obj.Maps{k}.apply(X);
            end
        end

        function g = inverse(obj)
            %INVERSE The inverse maps in reverse order.
            g = nuga.linalg.MapSequence(obj.Dimension, ...
                cellfun(@(f) f.inverse(), fliplr(obj.Maps), 'UniformOutput', false));
        end

        function g = toReflections(obj)
            %TOREFLECTIONS Every rotation replaced by its two reflections; an error for other scalings than reflections.
            maps = obj.Maps;
            for k = 1:numel(maps)
                if isa(maps{k}, 'nuga.linalg.PlanarRotation')
                    maps{k} = maps{k}.reflections();
                elseif ~(isa(maps{k}, 'nuga.linalg.DirectionalScaling') && maps{k}.Factor == -1)
                    error('nuga:ValueError', 'Only rotations and reflections can be written as reflections.');
                end
            end
            g = nuga.linalg.MapSequence(obj.Dimension, maps);
        end

        function g = reduced(obj)
            %REDUCED An equal sequence of at most n/2 rotations and one reflection (orthogonal maps only).
            g = nuga.linalg.MapSequence.orthogonal(obj.toMatrix());
        end

        function s = toString(obj)
            %TOSTRING Short description.
            s = sprintf('MapSequence of %d maps on R^%d', obj.Count, obj.Dimension);
        end

        function disp(obj)
            %DISP Print the description.
            fprintf('  %s\n', obj.toString());
        end
    end

    methods (Static)
        function g = rotations(matrix, tolerance)
            %ROTATIONS A rotation matrix as rotations in mutually orthogonal planes.
            %   rotations(R, tolerance = 1e-10); tolerance bounds the entries of R' * R - I.
            if nargin < 2, tolerance = 1e-10; end
            d = nuga.linalg.MapSequence.decompose(matrix, tolerance);
            if ~isempty(d.ReflectionNormal)
                error('nuga:ValueError', 'The matrix has determinant -1, so it is not a rotation.');
            end
            g = nuga.linalg.MapSequence(d.Dimensions, nuga.linalg.MapSequence.planes(d));
        end

        function g = orthogonal(matrix, tolerance)
            %ORTHOGONAL An orthogonal matrix as rotations in orthogonal planes and at most one reflection.
            if nargin < 2, tolerance = 1e-10; end
            d = nuga.linalg.MapSequence.decompose(matrix, tolerance);
            maps = nuga.linalg.MapSequence.planes(d);
            if ~isempty(d.ReflectionNormal)
                maps{end + 1} = nuga.linalg.HyperplaneReflection(d.ReflectionNormal);
            end
            g = nuga.linalg.MapSequence(d.Dimensions, maps);
        end

        function g = reflections(matrix, tolerance)
            %REFLECTIONS An orthogonal matrix as the smallest number of hyperplane reflections (Cartan-Dieudonne).
            if nargin < 2, tolerance = 1e-10; end
            g = nuga.linalg.MapSequence.orthogonal(matrix, tolerance).toReflections();
        end

        function g = scalings(matrix)
            %SCALINGS Any square matrix as directional scalings.
            %   A symmetric matrix gives its eigenvalues and eigenvectors. Any other matrix is R * P
            %   with P symmetric and R orthogonal: the scalings of P are followed by the reflections
            %   of R. Factors equal to 1 are left out.
            m = double(matrix);
            n = size(m, 1);
            if ~ismatrix(m) || size(m, 2) ~= n
                error('nuga:ValueError', 'The matrix must be square.');
            end
            if all(abs(m - m.') <= 1e-15 * norm(m, 'fro'), 'all')
                [factors, vectors] = nuga.kernels.Utils.eigh(0.5 * (m + m.'));
                rest = {};
            else
                [u, s, vectors] = svd(m);
                factors = diag(s);
                rest = {nuga.linalg.MapSequence.reflections(u * vectors.')};
            end
            keep = find(factors(:).' ~= 1);
            maps = arrayfun(@(k) nuga.linalg.DirectionalScaling(vectors(:, k), factors(k)), keep, ...
                'UniformOutput', false);
            g = nuga.linalg.MapSequence(n, [maps, rest]);
        end
    end

    methods (Hidden)
        function n = dimensionImpl(obj), n = obj.SpaceDimension; end

        function tf = swapsHandednessImpl(obj)
            %SWAPSHANDEDNESSIMPL An odd number of maps that swap handedness swaps it.
            tf = mod(sum(cellfun(@(f) f.SwapsHandedness, obj.Maps)), 2) == 1;
        end
    end

    methods (Static, Hidden)
        function d = decompose(matrix, tolerance)
            %DECOMPOSE The rotation planes of a matrix that is orthogonal within tolerance.
            m = double(matrix);
            if ~ismatrix(m) || size(m, 1) ~= size(m, 2) || any(abs(m.' * m - eye(size(m, 1))) > tolerance, 'all')
                error('nuga:ValueError', 'The matrix is not orthogonal.');
            end
            d = nuga.kernels.OrthogonalMatrixDecomposition(m);
        end

        function maps = planes(d)
            %PLANES The PlanarRotation objects of a decomposition.
            angles = d.Angles;
            maps = arrayfun(@(k) nuga.linalg.PlanarRotation(d.U(:, k), d.V(:, k), angles(k)), 1:size(d.U, 2), ...
                'UniformOutput', false);
        end
    end
end
