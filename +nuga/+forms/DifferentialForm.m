classdef DifferentialForm
    %DIFFERENTIALFORM An alternating form of a fixed degree at every point of a flat space.
    %   w = nuga.forms.DifferentialForm(space, degree, components)
    %
    %   components(x) returns the components of the form at the position x as the coefficients of a k-vector, see
    %   nuga.forms.AlternatingForm, or a number for the degree 0. The function must also work on multivectors with derivatives, as the
    %   usual functions do. So the exterior derivative is exact, and it can be applied again.
    %
    %   The exterior derivative, the wedge product, the pullback and the integral do not need a metric. Only the codifferential, the
    %   Laplacian, the Hodge dual and the conversions from and to fields do. Forms have up to 2^n components, so they are for small
    %   dimensions.
    %
    %   Factories (static)
    %     fromFunction constant coordinate fromComponents fromField flux
    %   Values and products
    %     at componentsAt wedge (or a ^ b) interiorProduct
    %   Derivatives
    %     exteriorDerivative codifferential laplacian hodgeDual toField pullBack
    %   Integrals
    %     integrate integrateAdaptive isClosed potential
    %   Arithmetic
    %     a + b, a - b, -a, s * a for a number or a function s of the position
    %
    %   Example: the area inside of a curve is the integral of (x dy - y dx) / 2
    %     ga = nuga.algebra.GeometricAlgebra.euclidean(2);
    %     w = nuga.forms.DifferentialForm.fromComponents(ga, 1, {1, @(x) -0.5 * x.coefficient(2); 2, @(x) 0.5 * x.coefficient(1)});
    %     ellipse = nuga.calculus.IntegrationDomain.curve(@(t) 3 * cos(t) * ga.vector(1, 0) + sin(t) * ga.vector(0, 1), 0, 2 * pi, ...
    %         'Periodic', true);
    %     w.integrate(ellipse)                                  % 9.4248
    %     w.exteriorDerivative().at(ga.vector(1, 2)).component([1 2])   % 1
    %
    %   See also nuga.forms.AlternatingForm, nuga.calculus.IntegrationDomain.

    properties (SetAccess = private)
        Algebra         % the algebra of the positions
        Degree          % the dimension of the curves, surfaces or solids that the form is for
    end

    properties (Access = private)
        Function
    end

    methods
        function obj = DifferentialForm(space, degree, components)
            %DIFFERENTIALFORM DifferentialForm(space, degree, components).
            if nargin == 0, return; end
            obj.Algebra = nuga.algebra.GeometricAlgebra.fromSpace(space);
            if isinf(obj.Algebra.Dimension)
                error('nuga:ValueError', 'Differential forms need an algebra with a fixed dimension.');
            end
            if ~(degree >= 0 && degree <= obj.Algebra.Dimension)
                error('nuga:ValueError', 'The degree is between 0 and the dimension.');
            end
            obj.Degree = degree;
            obj.Function = components;
        end

        % --------------------------------------------------------- values and products

        function c = componentsAt(obj, x)
            %COMPONENTSAT The components at x, a k-vector. The point may carry derivatives, and then the result does.
            c = nuga.calculus.MultivectorJet.fromNumber(obj.Algebra, obj.Function(x));
        end

        function w = at(obj, x)
            %AT The nuga.forms.AlternatingForm at a point.
            w = nuga.forms.AlternatingForm(obj.componentsAt(x), obj.Degree);
        end

        function c = wedge(a, b)
            %WEDGE The outer product of two forms.
            k = a.Degree + b.Degree;
            if k > a.Algebra.Dimension
                c = a.zeroForm();
            else
                c = a.with(k, @(x) op(a.componentsAt(x), b.componentsAt(x)));
            end
        end

        function c = mpower(a, b)
            %MPOWER a ^ b is the outer product.
            c = a.wedge(b);
        end

        function c = interiorProduct(obj, field)
            %INTERIORPRODUCT The interior product with a vector field, or with a constant vector.
            if obj.Degree == 0
                error('nuga:ValueError', 'A form of degree 0 has no interior product.');
            end
            if ~isa(field, 'function_handle'), field = @(x) field; end
            c = obj.with(obj.Degree - 1, @(x) elcp(field(x), obj.componentsAt(x)));
        end

        % ------------------------------------------------------------------ operators

        function c = plus(a, b)
            %PLUS The sum of two forms.
            if a.Degree ~= b.Degree || a.Algebra.Dimension ~= b.Algebra.Dimension
                error('nuga:ValueError', 'The forms have different degrees or dimensions.');
            end
            c = a.with(a.Degree, @(x) a.componentsAt(x) + b.componentsAt(x));
        end

        function c = uminus(a), c = a.with(a.Degree, @(x) -a.componentsAt(x)); end
        function c = minus(a, b), c = a + (-b); end

        function c = mtimes(a, s)
            %MTIMES The product with a number, or with a function of the position that has real values.
            if ~isa(a, 'nuga.forms.DifferentialForm'), [a, s] = deal(s, a); end
            if ~isa(s, 'function_handle'), s = @(x) s; end
            c = a.with(a.Degree, @(x) a.componentsAt(x) * s(x));
        end

        % ---------------------------------------------------------------- derivatives

        function c = exteriorDerivative(obj)
            %EXTERIORDERIVATIVE The form dw, whose integral over a domain is the integral of w over the boundary.
            %   This is Stokes' theorem. The exterior derivative of dw is zero.
            if obj.Degree == obj.Algebra.Dimension
                c = obj.zeroForm();
            else
                c = obj.with(obj.Degree + 1, @(x) obj.outerRate(x));
            end
        end

        function c = codifferential(obj)
            %CODIFFERENTIAL The adjoint of the exterior derivative, of degree k - 1.
            %   For the form of a vector field it is minus the divergence of the field.
            if obj.Degree == 0
                c = obj.with(0, @(x) 0);
                return;
            end
            up = nuga.forms.AlternatingForm.reciprocals(obj.Algebra);
            c = obj.with(obj.Degree - 1, @(x) -nuga.calculus.Operators.contract(@elcp, up, obj.rates(x)));
        end

        function c = laplacian(obj)
            %LAPLACIAN The Laplacian of every component. It has the sign of the usual Laplacian of functions.
            %   With the exterior derivative d and the codifferential D it is -(d D + D d) w.
            if obj.Degree == 0
                c = -obj.exteriorDerivative().codifferential();
            elseif obj.Degree == obj.Algebra.Dimension
                c = -obj.codifferential().exteriorDerivative();
            else
                c = -(obj.exteriorDerivative().codifferential() + obj.codifferential().exteriorDerivative());
            end
        end

        function c = hodgeDual(obj)
            %HODGEDUAL The Hodge dual at every point, see nuga.forms.AlternatingForm.hodgeDual.
            c = obj.with(obj.Algebra.Dimension - obj.Degree, @(x) nuga.forms.AlternatingForm.hodge(obj.componentsAt(x)));
        end

        function f = toField(obj)
            %TOFIELD The field of k-vectors that gives this form with fromField.
            f = @(x) nuga.forms.AlternatingForm.raise(obj.componentsAt(x));
        end

        function c = pullBack(obj, map, space)
            %PULLBACK The pullback along a map y -> f(y) from the given algebra or space, such as a change of coordinates.
            %   Its integral over a domain is the integral of this form over the image of the domain.
            ga = nuga.algebra.GeometricAlgebra.fromSpace(space);
            if obj.Degree > ga.Dimension
                error('nuga:ValueError', 'The pullback is zero, because the degree is larger than the dimension of the space of y.');
            end
            c = nuga.forms.DifferentialForm(ga, obj.Degree, @(y) obj.pulledBack(map, ga, y));
        end

        % ------------------------------------------------------------------ integrals

        function s = integrate(obj, domain, varargin)
            %INTEGRATE The integral over an oriented nuga.calculus.IntegrationDomain with the dimension of the degree.
            %   The option is 'Order', see IntegrationDomain.integrate.
            s = domain.integrateDirected(obj.integrand(domain), varargin{:});
        end

        function r = integrateAdaptive(obj, domain, varargin)
            %INTEGRATEADAPTIVE The integral with an error estimate; see IntegrationDomain.integrateAdaptive for the options.
            r = domain.integrateDirectedAdaptive(obj.integrand(domain), varargin{:});
        end

        function tf = isClosed(obj, points, tolerance)
            %ISCLOSED True if dw is zero at the given points, relative to the size of w and its derivatives (tolerance 1e-10).
            %   The points are the columns of a multivector. This is a test at these points and not a proof.
            if nargin < 3, tolerance = 1e-10; end
            tf = true;
            for k = 1:points.Count
                x = points.column(k);
                scale = enorm(obj.componentsAt(x)) + sum(enorm(obj.rates(x)));
                tf = tf && enorm(obj.outerRate(x)) <= tolerance * scale;
            end
        end

        function c = potential(obj, center, varargin)
            %POTENTIAL A form a with da = w for a closed form w, by the formula of Poincare.
            %   For the form of a conservative field it is the potential with the value 0 at the center (default: the origin).
            %   w must be closed and smooth on all segments from the center to the points of interest. The result is an integral over
            %   the segment with 'Order' Gauss nodes (default 16), so it is exact if the components are polynomials with a degree up to
            %   2 Order - k.
            if obj.Degree == 0
                error('nuga:ValueError', 'A form of degree 0 has no potential.');
            end
            if nargin < 2 || isempty(center), center = obj.Algebra.zero(); end
            o = nuga.calculus.IntegrationDomain.options(struct('Order', 16), varargin);
            rule = nuga.calculus.QuadratureRule.gaussLegendre(o.Order);
            c = obj.with(obj.Degree - 1, @(x) obj.homotopy(x, center, rule));
        end

        function disp(obj)
            %DISP Print the degree and the dimension.
            fprintf('  DifferentialForm of degree %d in %d dimensions\n', obj.Degree, obj.Algebra.Dimension);
        end
    end

    methods (Static)
        function w = fromFunction(space, f)
            %FROMFUNCTION A function with real values as a form of degree 0.
            w = nuga.forms.DifferentialForm(space, 0, f);
        end

        function w = constant(form)
            %CONSTANT The same alternating form at every point.
            w = nuga.forms.DifferentialForm(form.Algebra, form.Degree, @(x) form.Components);
        end

        function w = coordinate(space, varargin)
            %COORDINATE coordinate(space, i, j, ...) is dx_i ^ dx_j ^ ...
            w = nuga.forms.DifferentialForm.constant(nuga.forms.AlternatingForm.coordinate(space, varargin{:}));
        end

        function w = fromComponents(space, degree, components)
            %FROMCOMPONENTS The sum of f(x) dx_i ^ dx_j ^ ...
            %   components is a cell array with a row {[i j ...], f} for each term, where f is a function or a number. For y dx - x dy
            %   it is {1, @(x) x.coefficient(2); 2, @(x) -x.coefficient(1)}.
            ga = nuga.algebra.GeometricAlgebra.fromSpace(space);
            blades = cellfun(@(i) getfield(nuga.forms.AlternatingForm.fromComponents(ga, degree, {i, 1}), 'Components'), ...
                components(:, 1), 'UniformOutput', false); %#ok<GFLD>
            w = nuga.forms.DifferentialForm(ga, degree, @(x) nuga.forms.DifferentialForm.combination(ga, blades, components(:, 2), x));
        end

        function w = fromField(space, degree, field)
            %FROMFIELD The form of a field of k-vectors by the inner product.
            %   For a vector field F it is v -> F.v, and its integral along a curve is the work of F.
            ga = nuga.algebra.GeometricAlgebra.fromSpace(space);
            w = nuga.forms.DifferentialForm(ga, degree, ...
                @(x) nuga.forms.AlternatingForm.lower(nuga.calculus.MultivectorJet.fromNumber(ga, field(x))));
        end

        function w = flux(space, field)
            %FLUX The form of degree n - 1 whose integral over a hypersurface is the flux of a vector field.
            %   The flux through the boundary of a solid is the integral of the divergence. A surface has the orientation of its normal N
            %   if N followed by its tangent vectors has the orientation of the space.
            ga = nuga.algebra.GeometricAlgebra.fromSpace(space);
            volume = nuga.forms.AlternatingForm.volumeElement(ga);
            w = nuga.forms.DifferentialForm(ga, ga.Dimension - 1, @(x) elcp(field(x), volume));
        end
    end

    methods (Access = private)
        function c = with(obj, degree, f)
            %WITH Another form in the same algebra.
            c = nuga.forms.DifferentialForm(obj.Algebra, degree, f);
        end

        function c = zeroForm(obj)
            %ZEROFORM The form 0 of the highest degree.
            c = obj.with(obj.Algebra.Dimension, @(x) obj.Algebra.zero());
        end

        function r = rates(obj, x)
            %RATES The derivatives of the components by the coordinates, as the result of Operators.directional.
            r = nuga.calculus.Operators.directional(@(y) obj.componentsAt(y), x, obj.units());
        end

        function e = units(obj)
            %UNITS The basis vectors, one in each column.
            e = obj.Algebra.vectors(eye(obj.Algebra.Dimension));
        end

        function c = outerRate(obj, x)
            %OUTERRATE The components of dw at x.
            c = nuga.calculus.Operators.contract(@op, obj.units(), obj.rates(x));
        end

        function c = pulledBack(obj, map, ga, y)
            %PULLEDBACK The components of the pullback at y.
            m = ga.Dimension;
            units = ga.vectors(eye(m));
            r = nuga.calculus.Evaluation(map, nuga.calculus.Truncation.directions(m), {y}, {{1:m, units}});
            rows = cell(1, obj.Algebra.Dimension);
            rows(:) = {ga.zero()};
            for j = 1:m
                column = r.derivative(j);
                for i = 1:numel(rows), rows{i} = units.column(j) * column.coefficient(i) + rows{i}; end
            end
            c = nuga.calculus.MultivectorJet.outermorphism(rows, obj.componentsAt(r.derivative(0)));
        end

        function c = homotopy(obj, x, center, rule)
            %HOMOTOPY The components of the potential at x.
            d = x - center;
            c = obj.Algebra.zero();
            for k = 1:rule.Count
                t = rule.Nodes(k);
                c = elcp(d, obj.componentsAt(d * t + center)) * (rule.Weights(k) * t ^ (obj.Degree - 1)) + c;
            end
        end

        function f = integrand(obj, domain)
            %INTEGRAND The value of the form for the directed measure.
            if domain.Dimension ~= obj.Degree || domain.Algebra.Dimension ~= obj.Algebra.Dimension
                error('nuga:ValueError', 'A form of degree %d needs a domain with %d dimensions in the same space.', obj.Degree, obj.Degree);
            end
            f = @(x, blade) nuga.forms.AlternatingForm.pairing(obj.componentsAt(x), blade);
        end
    end

    methods (Static, Access = private)
        function total = combination(ga, blades, functions, x)
            %COMBINATION The sum of the blades times the values of functions or numbers.
            total = ga.zero();
            for k = 1:numel(blades)
                c = functions{k};
                if isa(c, 'function_handle'), c = c(x); end
                total = blades{k} * c + total;
            end
        end
    end
end
