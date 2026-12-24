classdef QuadraticSpaceBasisSpecs
    %QUADRATICSPACEBASISSPECS A canonical space with a named display basis, for text and LaTeX output.
    %   s = nuga.QuadraticSpaceBasisSpecs.vga(n) is the Euclidean space with the labels 1 ... n.
    %
    %   s = nuga.QuadraticSpaceBasisSpecs.cga(n) is the conformal space of n >= 4 dimensions (n - 2
    %   Euclidean ones), shown in the null basis (e_o, e_1, ..., e_(n-2), e_inf) with
    %   e_o = (e_- - e_+)/2 and e_inf = e_- + e_+. The coordinates of its elements refer to
    %   (e_1, ..., e_(n-2), e_+, e_-), as in nuga.geometry.CanonicalCGaGeometricSpace.
    %   cga(n, true) shows them in this orthogonal basis.
    %
    %     s.toText(x, tolerance)         text such as "2 <1> - 0.5 <o, 1>"
    %     s.toLatex(x, tolerance)        LaTeX text
    %     s.displayTerms(x, tolerance)   the coefficients in the display basis
    %   x is a number, a subspace of s.Space, or a nuga.algebra.Multivector in the same
    %   coordinates. Coefficients up to tolerance times the largest one are left out.
    %
    %   Example
    %     s = nuga.QuadraticSpaceBasisSpecs.cga(5);
    %     cga = nuga.geometry.CanonicalCGaGeometricSpace.create(3);
    %     s.toText(cga.point([1; 2; 0]))      % 1 <o> + ... in the null basis
    %
    %   See also nuga.CanonicalQuadraticSpace, nuga.algebra.Multivector.

    properties (SetAccess = private)
        Space               % the nuga.CanonicalQuadraticSpace
        EuclideanSpace      % the nuga.EuclideanQuadraticSpace of the Euclidean directions
        LatexLabels         % 1 x n cell array of LaTeX labels
        TextLabels          % 1 x n cell array of text labels
        BasisMap            % matrix from the coordinates of the space to those of the display basis
        BasisMapInverse     % its inverse
    end

    properties (Dependent)
        Dimension           % dimension n of the space
    end

    methods
        function n = get.Dimension(obj), n = obj.Space.Dimensions; end

        function terms = displayTerms(obj, x, tolerance)
            %DISPLAYTERMS Struct array with the fields Indices (1-based, into the labels) and Value, by grade.
            if nargin < 3, tolerance = 0.0; end
            plain = nuga.algebra.GeometricAlgebra.euclidean(obj.Dimension);
            if isa(x, 'nuga.algebra.Multivector')
                X = x.inAlgebra(plain);
            elseif isnumeric(x)
                X = plain.scalar(x);
            else
                X = nuga.algebra.Convert.fromSubspace(x).inAlgebra(plain);
            end
            X.requireOne();
            if ~isequal(obj.BasisMap, eye(obj.Dimension))
                X = nuga.algebra.Outermorphism(plain, obj.BasisMap).apply(X);
            end
            X = X.dropSmallTerms(tolerance * max([0.0; abs(X.Values)]));
            terms = struct('Indices', {}, 'Value', {});
            for k = 1:X.NumTerms
                terms(k).Indices = nuga.algebra.Basis.indicesOf(X.Blades(k));
                terms(k).Value = X.Values(k);
            end
            % By grade, then by the indices in lexicographic order
            keys = zeros(numel(terms), obj.Dimension + 1);
            for k = 1:numel(terms)
                keys(k, 1:numel(terms(k).Indices) + 1) = [numel(terms(k).Indices), terms(k).Indices];
            end
            [~, order] = sortrows(keys);
            terms = terms(order);
        end

        function s = toLatex(obj, x, tolerance)
            %TOLATEX LaTeX text in the display basis.
            if nargin < 3, tolerance = 0.0; end
            s = obj.formatTerms(obj.displayTerms(x, tolerance), obj.LatexLabels, ...
                '\boldsymbol{e}_{', ',', '}', '\times10^{', '}', '');
        end

        function s = toText(obj, x, tolerance)
            %TOTEXT Plain text in the display basis; "<>" marks the scalar part.
            if nargin < 3, tolerance = 0.0; end
            s = obj.formatTerms(obj.displayTerms(x, tolerance), obj.TextLabels, ...
                '<', ', ', '>', ' * 10^', '', '<>');
        end
    end

    methods (Static)
        function obj = vga(n)
            %VGA Euclidean space of n >= 2 dimensions with the labels 1 ... n.
            if n < 2
                error('nuga:ValueError', 'At least two dimensions are required.');
            end
            obj = nuga.QuadraticSpaceBasisSpecs();
            obj.Space = nuga.CanonicalQuadraticSpace.euclidean(n);
            obj.EuclideanSpace = nuga.EuclideanQuadraticSpace.euclidean(n);
            obj.LatexLabels = nuga.QuadraticSpaceBasisSpecs.numberLabels(n);
            obj.TextLabels = obj.LatexLabels;
            obj.BasisMap = eye(n);
            obj.BasisMapInverse = eye(n);
        end

        function obj = cga(n, orthogonal)
            %CGA Conformal space of n >= 4 dimensions in the null basis, or with orthogonal = true in the basis (..., e_+, e_-).
            if nargin < 2, orthogonal = false; end
            if n < 4
                error('nuga:ValueError', 'At least four dimensions are required.');
            end
            obj = nuga.QuadraticSpaceBasisSpecs();
            obj.Space = nuga.CanonicalQuadraticSpace.minkowski(n);
            obj.EuclideanSpace = nuga.EuclideanQuadraticSpace.euclidean(n - 2);
            labels = nuga.QuadraticSpaceBasisSpecs.numberLabels(n - 2);
            if orthogonal
                obj.LatexLabels = [labels, {'+', '-'}];
                obj.TextLabels = obj.LatexLabels;
                obj.BasisMap = eye(n);
                obj.BasisMapInverse = eye(n);
            else
                obj.LatexLabels = [{'o'}, labels, {'\infty'}];
                obj.TextLabels = [{'o'}, labels, {'∞'}];
                [obj.BasisMap, obj.BasisMapInverse] = nuga.QuadraticSpaceBasisSpecs.cgaBasisMatrices(n - 2);
            end
        end

        function [forward, inverse] = cgaBasisMatrices(n)
            %CGABASISMATRICES Coordinate maps between (e_1 ... e_n, e_+, e_-) and (e_o, e_1 ... e_n, e_inf).
            forward = zeros(n + 2);
            forward(2:n + 1, 1:n) = eye(n);
            forward([1, n + 2], n + 1) = [-1.0; 0.5];
            forward([1, n + 2], n + 2) = [1.0; 0.5];
            inverse = zeros(n + 2);
            inverse(1:n, 2:n + 1) = eye(n);
            inverse(n + 1:n + 2, 1) = [-0.5; 0.5];
            inverse(n + 1:n + 2, n + 2) = [1.0; 1.0];
        end
    end

    methods (Static, Hidden)
        function labels = numberLabels(n)
            %NUMBERLABELS {'1', '2', ..., 'n'}.
            labels = arrayfun(@(i) sprintf('%d', i), 1:n, 'UniformOutput', false);
        end

        function s = formatTerms(terms, labels, open, separator, close, powerOpen, powerClose, scalarSuffix)
            %FORMATTERMS Shared code of toText and toLatex.
            s = '';
            for k = 1:numel(terms)
                value = terms(k).Value;
                number = sprintf('%.8G', abs(value));
                e = strfind(number, 'E');
                if ~isempty(e)
                    number = [number(1:e - 1), powerOpen, sprintf('%d', str2double(number(e + 1:end))), powerClose];
                end
                if isempty(terms(k).Indices)
                    body = [number, scalarSuffix];
                else
                    body = [open, strjoin(labels(terms(k).Indices), separator), close];
                    if abs(value) ~= 1, body = [number, ' ', body]; end %#ok<AGROW>
                end
                if k > 1 && value < 0
                    s = [s, ' - ', body]; %#ok<AGROW>
                elseif k > 1
                    s = [s, ' + ', body]; %#ok<AGROW>
                elseif value < 0
                    s = ['-', body];
                else
                    s = body;
                end
            end
            if isempty(s), s = '0'; end
        end
    end
end
