classdef NumericalLinearAlgebraTolerances
    %NUMERICALLINEARALGEBRATOLERANCES Tolerance set used by every NuGA space.
    %   Port of NumericalLinearAlgebraTolerances (nuga.tolerances). Value class:
    %   every "with" method returns a new object.
    %
    %   Zero         exact-zero tests (zero vectors, zero weights, zero pivots)
    %   Geometric    frames that agree, span/containment/isoclinicity predicates
    %   Equivalence  eigenvalue clustering, relative skew-symmetry, isotropy, validity
    %   Convergence  stopping tests of Newton and Karcher iterations
    %   Rank         pseudo-inverse and singular-value cut-offs
    %   Dimensions   the dimension the set was built for
    %
    %   t = nuga.NumericalLinearAlgebraTolerances()                 defaults, Dimensions = 1
    %   t = nuga.NumericalLinearAlgebraTolerances('Zero', 1e-13, ...)  name-value overrides
    %   t = nuga.NumericalLinearAlgebraTolerances.fromDimensions(n, zeroTolerance)

    properties (Constant)
        MACHINE_EPSILON = 2.220446049250313e-16
    end

    properties (SetAccess = immutable)
        Dimensions  = 1
        Zero        = 1e-12
        Geometric   = 1e-9
        Equivalence = 1e-10
        Convergence = 1e-13
        Rank        = 1e-10
    end

    methods
        function obj = NumericalLinearAlgebraTolerances(varargin)
            %NUMERICALLINEARALGEBRATOLERANCES Build a tolerance set from name-value pairs.
            if mod(numel(varargin), 2) ~= 0
                error('nuga:ValueError', 'Arguments must be name-value pairs.');
            end
            for k = 1:2:numel(varargin)
                name = char(varargin{k});
                value = double(varargin{k + 1});
                switch lower(name)
                    case 'dimensions',  obj.Dimensions = value;
                    case 'zero',        obj.Zero = value;
                    case 'geometric',   obj.Geometric = value;
                    case 'equivalence', obj.Equivalence = value;
                    case 'convergence', obj.Convergence = value;
                    case 'rank',        obj.Rank = value;
                    otherwise
                        error('nuga:ValueError', 'Unknown tolerance "%s".', name);
                end
            end
        end

        function t = setDimensions(obj, dimensions)
            %SETDIMENSIONS Copy of this set with another Dimensions value.
            t = obj.with('Dimensions', dimensions);
        end

        function t = with(obj, varargin)
            %WITH Copy of this set with some values replaced (dataclasses.replace).
            args = {'Dimensions', obj.Dimensions, 'Zero', obj.Zero, ...
                'Geometric', obj.Geometric, 'Equivalence', obj.Equivalence, ...
                'Convergence', obj.Convergence, 'Rank', obj.Rank};
            for k = 1:2:numel(varargin)
                idx = find(strcmpi(args(1:2:end), varargin{k}), 1);
                if isempty(idx)
                    error('nuga:ValueError', 'Unknown tolerance "%s".', varargin{k});
                end
                args{2 * idx} = varargin{k + 1};
            end
            t = nuga.NumericalLinearAlgebraTolerances(args{:});
        end

        function tf = isValid(obj)
            %ISVALID True when Dimensions >= 0 and every tolerance is finite and positive.
            values = [obj.Zero, obj.Geometric, obj.Equivalence, obj.Convergence, obj.Rank];
            tf = obj.Dimensions >= 0 && all(isfinite(values) & values > 0);
        end

        function tol = metricCheckTolerance(obj, n)
            %METRICCHECKTOLERANCE Relative tolerance of Gram-based tests.
            %   The larger of Geometric and a multiple of the rounding error of a
            %   length-n dot product.
            if nargin < 2 || isempty(n)
                n = obj.Dimensions;
            end
            tol = max(obj.Geometric, 64.0 * nuga.NumericalLinearAlgebraTolerances.MACHINE_EPSILON * max(1, n));
        end

        function tf = eq(a, b)
            %EQ Value equality (dataclass __eq__).
            tf = isa(b, 'nuga.NumericalLinearAlgebraTolerances') && ...
                a.Dimensions == b.Dimensions && a.Zero == b.Zero && ...
                a.Geometric == b.Geometric && a.Equivalence == b.Equivalence && ...
                a.Convergence == b.Convergence && a.Rank == b.Rank;
        end

        function s = toString(obj)
            %TOSTRING Text form (Python repr).
            s = sprintf(['NumericalLinearAlgebraTolerances(dimensions=%d, zero=%g, geometric=%g, ' ...
                'equivalence=%g, convergence=%g, rank=%g)'], obj.Dimensions, obj.Zero, ...
                obj.Geometric, obj.Equivalence, obj.Convergence, obj.Rank);
        end

        function disp(obj)
            %DISP One line of text, as NuGApy prints the object.
            fprintf('  %s\n', obj.toString());
        end
    end

    methods (Static)
        function t = fromDimensions(dimensions, zeroTolerance)
            %FROMDIMENSIONS Default set for a dimension, optionally with another Zero tolerance.
            t = nuga.NumericalLinearAlgebraTolerances('Dimensions', dimensions);
            if nargin >= 2 && ~isempty(zeroTolerance)
                t = t.with('Zero', zeroTolerance);
            end
        end

        function t = resolve(dimensions, tolerances)
            %RESOLVE Tolerances argument of the space factories: [] (defaults), a set, or a Zero value.
            if nargin < 2 || isempty(tolerances)
                t = nuga.NumericalLinearAlgebraTolerances.fromDimensions(dimensions);
            elseif isa(tolerances, 'nuga.NumericalLinearAlgebraTolerances')
                t = tolerances.setDimensions(dimensions);
            else
                t = nuga.NumericalLinearAlgebraTolerances.fromDimensions(dimensions, double(tolerances));
            end
        end
    end
end
