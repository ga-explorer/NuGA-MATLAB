classdef OracleCommon
    %ORACLECOMMON Helpers shared by the oracle evaluators (port of validations/oracle_common.py).
    %   Used by the Spaces, Subspaces, Bivectors and Similitudes oracles:
    %   * field kinds of a nuga.validations.ProblemRecord (COLUMNS, MAP, SKEW, PLUCKER,
    %     SCALAR, LOCAL, FIXED), so that conversions, transports and perturbations are written
    %     once;
    %   * the configuration list getWittConfigurations (C# GetSpaces of every oracle);
    %   * DD kernels (normSq, dot, outerProduct, reflect, versor, unitColumns, ...);
    %   * invocation helpers turning a contestant's output (doubles, subspaces) into oracle
    %     values (mat, vec, num, decision, flags, blade, bladeList, propertyTruth).
    %   Needs the Symbolic Math Toolbox, like every oracle class; the library never does.
    %   ProblemRecord (a class of the same Python module) has its own file.

    properties (Constant)
        COLUMNS = 'columns'     % vectors and bases: T*X
        MAP = 'map'             % linear maps: T*X*T'
        SKEW = 'skew'           % skew coefficient matrices: T*X*T', rounded skew
        PLUCKER = 'plucker'     % Plucker coordinates: compound(T)*X
        SCALAR = 'scalar'       % scalars and weights: unchanged
        LOCAL = 'local'         % local coordinates: not transported, but rounded and perturbed
        FIXED = 'fixed'         % index-defined or discrete data: never transported, rounded or perturbed
        INV_SQRT2_DD = nuga.validations.OracleCommon.invSqrt2()   % 1/sqrt(2) in DD
    end

    methods (Static)
        function configs = getWittConfigurations(minDim, maxDim)
            %GETWITTCONFIGURATIONS Struct array (Name, Space) of the oracle configurations (C# GetSpaces).
            configs = struct('Name', {}, 'Space', {});
            W = @nuga.WittQuadraticSpace.witt;
            for n = max(2, minDim):maxDim
                configs(end + 1) = struct('Name', 'Euclidean', 'Space', nuga.WittQuadraticSpace.euclidean(n)); %#ok<AGROW>
            end
            for n = max(2, minDim):maxDim
                configs(end + 1) = struct('Name', sprintf('AntiEuclidean Witt(0,%d)', n), 'Space', W(0, n)); %#ok<AGROW>
            end
            for n = max(2, minDim):maxDim
                configs(end + 1) = struct('Name', 'Minkowski', 'Space', nuga.WittQuadraticSpace.minkowski(n)); %#ok<AGROW>
            end
            for n = max(3, minDim):maxDim
                configs(end + 1) = struct('Name', sprintf('Lorentzian Witt(1,%d)', n - 1), 'Space', W(1, n - 1)); %#ok<AGROW>
            end
            for n = max(2, minDim):maxDim
                if mod(n, 2) == 0
                    configs(end + 1) = struct('Name', sprintf('Split Witt(%d,%d)', n / 2, n / 2), ...
                        'Space', W(n / 2, n / 2)); %#ok<AGROW>
                end
            end
            for n = max(5, minDim):maxDim
                configs(end + 1) = struct('Name', sprintf('Witt(%d,2)', n - 2), 'Space', W(n - 2, 2)); %#ok<AGROW>
                configs(end + 1) = struct('Name', sprintf('Witt(2,%d)', n - 2), 'Space', W(2, n - 2)); %#ok<AGROW>
            end
            for n = max(7, minDim):maxDim
                configs(end + 1) = struct('Name', sprintf('Witt(%d,3)', n - 3), 'Space', W(n - 3, 3)); %#ok<AGROW>
            end
        end

        function s = configurationNameOf(space, name)
            %CONFIGURATIONNAMEOF 'Witt(p,q)' for an empty name, otherwise 'name (p,q)'.
            p = space.PositiveDimensions;
            q = space.NegativeDimensions;
            if nargin < 2 || isempty(strtrim(name))
                s = sprintf('Witt(%d,%d)', p, q);
            else
                s = sprintf('%s (%d,%d)', name, p, q);
            end
        end

        function out = exactHadamard(h)
            %EXACTHADAMARD The Hadamard matrix with its +-1/sqrt(2) entries replaced by their DD values.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            h = double(h);
            a = abs(h);
            special = a ~= 0.0 & a ~= 1.0 & abs(a - 0.70710678118654752) <= 1e-15;
            values = nuga.validations.DD.dd(h);
            inv = nuga.validations.OracleCommon.INV_SQRT2_DD;
            if any(special(:) & h(:) > 0)
                values(special & h > 0) = inv;
            end
            if any(special(:) & h(:) < 0)
                values(special & h < 0) = -inv;
            end
            out = nuga.validations.DDMatrix.wrap(values, size(h, 1), size(h, 2));
        end

        function r = skewReal(m)
            %SKEWREAL Upper triangle mirrored with a negative sign, zero diagonal (C# Skew).
            r = triu(double(m), 1);
            lower = -r.';
            mask = tril(true(size(r)), -1);
            r(mask) = lower(mask);
        end

        % ------------------------------------------------------------ DD kernels

        function s = normSq(metric, v)
            %NORMSQ v'*M*v (DD scalar).
            m = v.transpose() * (metric * v);
            s = m.A(1, 1);
        end

        function s = dot(u, v)
            %DOT u'*v (DD scalar).
            m = u.transpose() * v;
            s = m.A(1, 1);
        end

        function m = outerProduct(a, b)
            %OUTERPRODUCT a*b' - b*a'.
            m = a * b.transpose() - b * a.transpose();
        end

        function y = reflect(metric, normal, x)
            %REFLECT R_n*X = X - 2*n*(n'*M*X)/<n, n> for every column of X.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            mn = metric * normal;
            nn = normal.transpose() * mn;
            factor = nuga.validations.DD.dd(2.0) / nn.A(1, 1);
            mx = mn.transpose() * x;
            coefficients = mx.scale(factor);
            y = x - normal * coefficients;
        end

        function result = versor(metric, normals, x)
            %VERSOR R_1*R_2*...*R_k*X, the last reflection applied first.
            result = x;
            for r = normals.Columns:-1:1
                result = nuga.validations.OracleCommon.reflect(metric, normals.column(r), result);
            end
        end

        function out = unitColumns(n, varargin)
            %UNITCOLUMNS n x k matrix whose column j is the unit vector e_{indices(j)} (1-based indices).
            indices = [varargin{:}];
            a = sym(zeros(n, numel(indices)));
            for j = 1:numel(indices)
                a(indices(j), j) = nuga.validations.DD.ONE;
            end
            out = nuga.validations.DDMatrix.wrap(a, n, numel(indices));
        end

        function c = conditionNumber(a)
            %CONDITIONNUMBER sigma_max / sigma_min of a frame (+Inf when rank deficient, 1 for no column).
            if a.Columns == 0
                c = 1.0;
                return;
            end
            s = svd(a.toReal());
            smallest = s(min(a.Rows, a.Columns));
            if smallest > 0.0
                c = s(1) / smallest;
            else
                c = Inf;
            end
        end

        function m = columnDd(values)
            %COLUMNDD The n x 1 DDMatrix of a double vector.
            m = nuga.validations.DDMatrix.fromVector(double(values));
        end

        % ------------------------------------------------------------ invocation helpers

        function v = get(obj, name)
            %GET Property value, or the value of a zero-argument method (name in MATLAB form).
            if isprop(obj, name)
                v = obj.(name);
            else
                v = feval(name, obj);
            end
        end

        function v = mat(m)
            %MAT MatrixValue of a double matrix.
            v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.fromReal(double(m)));
        end

        function v = vec(x)
            %VEC MatrixValue of a double vector (n x 1).
            v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.fromVector(double(x)));
        end

        function v = num(x)
            %NUM ScalarValue of a double.
            v = nuga.validations.ScalarValue(nuga.validations.DD.dd(double(x)));
        end

        function v = decision(value)
            %DECISION A contestant's decision (DecisionValue.actual).
            v = nuga.validations.DecisionValue.actual(logical(value));
        end

        function v = flags(varargin)
            %FLAGS StorageValue of the arguments as doubles (true/false -> 1/0).
            data = zeros(numel(varargin), 1);
            for k = 1:numel(varargin)
                data(k) = double(varargin{k});
            end
            v = nuga.validations.StorageValue(data);
        end

        function b = basisOf(subspace, n)
            %BASISOF The basis matrix of a subspace as a DDMatrix (n x 0 for a scalar).
            if subspace.SubspaceDimensions == 0
                b = nuga.validations.DDMatrix(n, 0);
                return;
            end
            b = nuga.validations.DDMatrix.fromReal(double(subspace.getBasisMatrix()));
        end

        function v = blade(subspace, n, unoriented)
            %BLADE BladeValue of a subspace (basis and weight).
            if nargin < 3
                unoriented = false;
            end
            v = nuga.validations.BladeValue.fromBasis(nuga.validations.OracleCommon.basisOf(subspace, n), ...
                nuga.validations.DD.dd(double(subspace.Weight)), unoriented);
        end

        function v = bladeList(subspaces, n)
            %BLADELIST BladeListValue of a cell array of subspaces (unoriented blades).
            items = cell(1, numel(subspaces));
            for k = 1:numel(subspaces)
                items{k} = nuga.validations.OracleCommon.blade(subspaces{k}, n, true);
            end
            v = nuga.validations.BladeListValue(items);
        end

        function v = propertyTruth(description)
            %PROPERTYTRUTH A truth scored by the defect a contestant computed from its own output (+Inf: violated).
            v = nuga.validations.ResidualValue(@nuga.validations.OracleCommon.propertyResidual, description);
        end

        function g = rng(seed)
            %RNG The random source passed to a library draw (C# new Random(seed)): a RandStream.
            g = nuga.validations.CsRandom(seed).Generator;
        end
    end

    methods (Static, Hidden)
        function v = invSqrt2()
            %INVSQRT2 1/sqrt(2) at DD precision (initialiser of INV_SQRT2_DD).
            g = nuga.validations.DD.usePrecisionDigits(); %#ok<NASGU>
            v = vpa(1) / sqrt(vpa(sym(2)));
        end

        function s = propertyResidual(actual)
            %PROPERTYRESIDUAL Residual of propertyTruth: the actual scalar, +Inf as 'property violated'.
            if isa(actual, 'nuga.validations.ScalarValue')
                v = double(actual.Value);
                if v == Inf
                    s = nuga.validations.Score(Inf, 'property violated');
                    return;
                end
                s = nuga.validations.Score(v);
                return;
            end
            s = nuga.validations.Score(Inf, sprintf('unexpected output type %s', nuga.validations.Harness.shortName(actual)));
        end
    end
end
