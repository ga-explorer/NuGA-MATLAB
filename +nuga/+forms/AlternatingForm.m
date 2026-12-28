classdef AlternatingForm
    %ALTERNATINGFORM A number w(v_1, ..., v_k) that is linear in k vectors and changes its sign when two of them change places.
    %   A form of degree 1 is a linear form, and one of degree 0 is a number. The components are the values for the basis vectors,
    %   w(e_i, e_j, ...). They are stored as the coefficients of a k-vector, but the values do not depend on a metric. So the forms work
    %   in every algebra, including the degenerate ones of PGA. Only the methods for vectors, inner products and the Hodge dual need the
    %   metric.
    %
    %   Factories (static)
    %     linear fromComponents coordinate volume fromMultivector fromBilinear
    %   Values and products
    %     w.evaluate(v1, v2, ...)   component   wedge (or a ^ b)   interiorProduct   pullBack
    %   With the metric
    %     toMultivector innerProduct hodgeDual toBilinear
    %   Arithmetic
    %     a + b, a - b, -a, s * a, a / s
    %
    %   Example
    %     ga = nuga.algebra.GeometricAlgebra.euclidean(3);
    %     dx = nuga.forms.AlternatingForm.coordinate(ga, 1); dy = nuga.forms.AlternatingForm.coordinate(ga, 2);
    %     area = dx ^ dy;
    %     area.evaluate([1 0 5], [2 3 7])      % the area 3 of the shadow in the xy plane
    %
    %   See also nuga.forms.DifferentialForm, nuga.forms.BilinearForm.

    properties (SetAccess = private)
        Degree          % the number of vectors
        Components      % the values for the basis vectors, as the coefficients of a k-vector
    end

    properties (Dependent)
        Algebra         % the nuga.algebra.GeometricAlgebra
    end

    methods
        function obj = AlternatingForm(components, degree)
            %ALTERNATINGFORM AlternatingForm(X) with the coefficients of a k-vector X as the components.
            %   The degree as the second argument is only necessary for the form 0.
            if nargin == 0, return; end
            grades = components.grades(0);
            if nargin < 2, degree = max([0, reshape(grades, 1, [])]); end
            if any(grades ~= degree)
                error('nuga:ValueError', 'The components of a form have one grade, its degree.');
            end
            if degree < 0 || degree > components.Algebra.Dimension
                error('nuga:ValueError', 'The degree is between 0 and the dimension.');
            end
            obj.Degree = degree;
            obj.Components = components;
        end

        function ga = get.Algebra(obj), ga = obj.Components.Algebra; end

        % --------------------------------------------------------- values and products

        function s = evaluate(obj, varargin)
            %EVALUATE The number w(v_1, ..., v_k) for multivectors or coordinates of vectors.
            %   One argument can also be the k-vector v_1 ^ ... ^ v_k. A k-vector with several columns gives one number for each.
            if isscalar(varargin) && ~isnumeric(varargin{1})
                blade = varargin{1};
            elseif numel(varargin) == obj.Degree
                blade = obj.Algebra.scalar(1);
                for i = 1:obj.Degree, blade = op(blade, obj.toVector(varargin{i})); end
            else
                error('nuga:ValueError', 'Expected %d vectors.', obj.Degree);
            end
            s = nuga.forms.AlternatingForm.pairing(obj.Components, blade);
        end

        function c = component(obj, indices)
            %COMPONENT The component w(e_i, e_j, ...) for a list of indices.
            c = obj.Components.coefficient(indices);
        end

        function c = wedge(a, b)
            %WEDGE The outer product of two forms. For two linear forms its value is a(u) b(v) - a(v) b(u).
            c = nuga.forms.AlternatingForm(op(a.Components, b.Components), min(a.Degree + b.Degree, a.Algebra.Dimension));
        end

        function c = mpower(a, b)
            %MPOWER a ^ b is the outer product.
            c = a.wedge(b);
        end

        function c = interiorProduct(obj, v)
            %INTERIORPRODUCT The form (v_2, ..., v_k) -> w(v, v_2, ..., v_k).
            if obj.Degree == 0
                error('nuga:ValueError', 'A form of degree 0 has no interior product.');
            end
            c = nuga.forms.AlternatingForm(elcp(obj.toVector(v), obj.Components), obj.Degree - 1);
        end

        function c = pullBack(obj, map, space)
            %PULLBACK The form w(f(v_1), f(v_2), ...) for a linear map f into the space of this form.
            %   map is a nuga.outermorphisms.Outermorphism, or a matrix together with the algebra or space of its columns. The
            %   pullback uses the transpose of the matrix, not the adjoint, so it works in degenerate metrics.
            A = map;
            if ~isnumeric(map)
                A = map.Matrix;
                if nargin < 3, space = map.InputSpace; end
            elseif nargin < 3
                error('nuga:ValueError', 'A matrix needs the algebra or the space of its columns.');
            end
            ga = nuga.algebra.GeometricAlgebra.fromSpace(space);
            if ~isequal(size(A), [obj.Algebra.Dimension, ga.Dimension])
                error('nuga:ValueError', 'Expected a %d x %d matrix.', obj.Algebra.Dimension, ga.Dimension);
            end
            rows = nuga.forms.AlternatingForm.columnsOf(ga.vectors(A.'));
            c = nuga.forms.AlternatingForm(nuga.calculus.MultivectorJet.outermorphism(rows, obj.Components), obj.Degree);
        end

        % ------------------------------------------------------------------ operators

        function c = plus(a, b), a.check(b); c = nuga.forms.AlternatingForm(a.Components + b.Components, a.Degree); end
        function c = minus(a, b), a.check(b); c = nuga.forms.AlternatingForm(a.Components - b.Components, a.Degree); end
        function c = uminus(a), c = nuga.forms.AlternatingForm(-a.Components, a.Degree); end
        function c = mrdivide(a, s), c = nuga.forms.AlternatingForm(a.Components / s, a.Degree); end

        function c = mtimes(a, s)
            %MTIMES The product of a form and a number.
            if isnumeric(a), [a, s] = deal(s, a); end
            c = nuga.forms.AlternatingForm(a.Components * s, a.Degree);
        end

        function tf = isClose(a, b, varargin)
            %ISCLOSE True if the components are equal within a tolerance; the options are those of Multivector.isClose.
            tf = a.Degree == b.Degree && a.Components.isClose(b.Components, varargin{:});
        end

        % --------------------------------------------------------------------- metric

        function x = toMultivector(obj)
            %TOMULTIVECTOR The k-vector whose inner product with v_1 ^ ... ^ v_k is w(v_1, ..., v_k).
            %   For a linear form it is the vector a with a.v = w(v). A degenerate metric is an error.
            x = nuga.forms.AlternatingForm.raise(obj.Components);
        end

        function b = toBilinear(obj, space)
            %TOBILINEAR A form of degree 2 as a nuga.forms.BilinearForm of a space.
            if obj.Degree ~= 2
                error('nuga:ValueError', 'Only a form of degree 2 is a bilinear form.');
            end
            b = nuga.forms.BilinearForm(space, obj.Components.toSkewMatrix(space.Dimensions));
        end

        function s = innerProduct(a, b)
            %INNERPRODUCT The inner product of the k-vectors of both forms. For dx_i ^ dx_j ^ ... in a Euclidean basis it is 1.
            a.check(b);
            s = nuga.forms.AlternatingForm.pairing(a.Components, b.toMultivector());
        end

        function c = hodgeDual(obj)
            %HODGEDUAL The form *w of degree n - k with a ^ *w = <a, w> vol for every form a of degree k.
            c = nuga.forms.AlternatingForm(nuga.forms.AlternatingForm.hodge(obj.Components), obj.Algebra.Dimension - obj.Degree);
        end

        function disp(obj)
            %DISP Print the degree and the components.
            fprintf('  AlternatingForm of degree %d with the components %s\n', obj.Degree, obj.Components.toString());
        end
    end

    methods (Static)
        function w = linear(space, coefficients)
            %LINEAR The linear form v -> sum(c .* v).
            ga = nuga.algebra.GeometricAlgebra.fromSpace(space);
            w = nuga.forms.AlternatingForm(ga.vector(coefficients), 1);
        end

        function w = fromComponents(space, degree, components)
            %FROMCOMPONENTS The form with the given values for the basis vectors.
            %   components is a cell array with a row {[i j ...], w(e_i, e_j, ...)} for each component that is not zero. For each set of
            %   basis vectors give one order.
            ga = nuga.algebra.GeometricAlgebra.fromSpace(space);
            total = ga.zero();
            for k = 1:size(components, 1)
                index = components{k, 1};
                if numel(index) ~= degree || numel(unique(index)) ~= degree
                    error('nuga:ValueError', 'Expected %d different basis vectors.', degree);
                end
                total = total + ga.bladeTerm(index, components{k, 2});
            end
            w = nuga.forms.AlternatingForm(total, degree);
        end

        function w = coordinate(space, varargin)
            %COORDINATE coordinate(space, i, j, ...) is dx_i ^ dx_j ^ ..., which is 1 for the basis vectors e_i, e_j, ...
            index = [varargin{:}];
            w = nuga.forms.AlternatingForm.fromComponents(space, numel(index), {index, 1});
        end

        function w = volume(space)
            %VOLUME The signed volume of n vectors in the metric.
            ga = nuga.algebra.GeometricAlgebra.fromSpace(space);
            w = nuga.forms.AlternatingForm(nuga.forms.AlternatingForm.volumeElement(ga), ga.Dimension);
        end

        function w = fromMultivector(x, varargin)
            %FROMMULTIVECTOR The form with the inner products as its values.
            %   A vector a gives v -> a.v, and a blade a ^ b ^ ... gives the determinant of the inner products. The degree as the
            %   second argument is only necessary for x = 0.
            w = nuga.forms.AlternatingForm(nuga.forms.AlternatingForm.lower(x), varargin{:});
        end

        function w = fromBilinear(form)
            %FROMBILINEAR The skew part of a bilinear form.
            ga = nuga.algebra.GeometricAlgebra.fromSpace(form.Space);
            w = nuga.forms.AlternatingForm(ga.bivector(0.5 * (form.Matrix - form.Matrix.')), 2);
        end
    end

    methods (Access = private)
        function v = toVector(obj, v)
            %TOVECTOR The coordinates of a vector as a multivector.
            if isnumeric(v), v = obj.Algebra.vector(v); end
        end

        function check(a, b)
            %CHECK Error for different degrees.
            if a.Degree ~= b.Degree
                error('nuga:ValueError', 'The forms have different degrees.');
            end
        end
    end

    methods (Static, Hidden)
        % These functions work on the components, which may carry derivatives.

        function s = pairing(components, blade)
            %PAIRING The sum of the products of equal components.
            s = esp(reverse(components), blade);
        end

        function x = lower(x)
            %LOWER The components of the form of a multivector.
            G = x.Algebra.metricMatrix(x.Algebra.Dimension);
            x = nuga.calculus.MultivectorJet.outermorphism(nuga.forms.AlternatingForm.columnsOf(x.Algebra.vectors(G)), x);
        end

        function x = raise(x)
            %RAISE The multivector of a form.
            rows = nuga.forms.AlternatingForm.columnsOf(nuga.forms.AlternatingForm.reciprocals(x.Algebra));
            x = nuga.calculus.MultivectorJet.outermorphism(rows, x);
        end

        function x = hodge(x)
            %HODGE The components of the Hodge dual.
            volume = nuga.forms.AlternatingForm.volumeElement(x.Algebra);
            x = elcp(reverse(nuga.forms.AlternatingForm.raise(x)), volume);
        end

        function x = reciprocals(ga)
            %RECIPROCALS The reciprocal vectors of the basis vectors, one in each column.
            G = ga.metricMatrix(ga.Dimension);
            s = svd(G);
            if ~(s(end) > 1e-12 * s(1))
                error('nuga:ValueError', 'This needs a metric that is not degenerate.');
            end
            G = inv(G);
            x = ga.vectors(0.5 * (G + G.'));
        end

        function x = volumeElement(ga)
            %VOLUMEELEMENT The pseudoscalar with the volume 1.
            x = ga.pseudoscalar() * sqrt(abs(det(ga.metricMatrix(ga.Dimension))));
        end

        function list = columnsOf(x)
            %COLUMNSOF The columns of a multivector as a cell array.
            list = arrayfun(@(k) x.column(k), 1:x.Count, 'UniformOutput', false);
        end
    end
end
