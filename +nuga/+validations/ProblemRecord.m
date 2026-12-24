classdef ProblemRecord < dynamicprops
    %PROBLEMRECORD A trial's inputs in one representation, with a field-kind table (port of oracle_common.ProblemRecord).
    %   An input record holds doubles (vectors are columns); a problem record holds
    %   nuga.validations.DDMatrix values (vectors n x 1) and DD scalars, plus Frame and Tol.
    %   The kind of each field (OracleCommon.COLUMNS, MAP, SKEW, PLUCKER, SCALAR, LOCAL, FIXED)
    %   says how it is converted (toProblem / round), transported and perturbed, so that these
    %   are written once for every oracle.
    %
    %   r = nuga.validations.ProblemRecord(kinds, values, frame, tol, vectorFields)
    %     kinds        struct: field name -> kind; its field order is the iteration order
    %                  (Python dict order) and so the order of the random draws in perturb
    %     values       struct with the same field names
    %     frame, tol   [] for an input record
    %     vectorFields cellstr of the COLUMNS fields that are vectors (rounded to columns)
    %
    %   Field access is by property: Python x.sub_basis is x.SubBasis (field names are given in
    %   UpperCamelCase by the evaluator; each becomes a dynamic property). Python
    %   object.__setattr__(record, name, v) / record.name = v for a name outside the kind table
    %   is r.setField(name, v) (such fields are not converted, transported or perturbed).
    %   N, M and Mu are the frame's dimension, metric (DDMatrix) and metric entry scale.

    properties (SetAccess = protected)
        Frame = []      % nuga.validations.OracleFrame ([] for an input record)
        Tol = []        % the evaluator's tolerance record ([] for an input record)
    end

    properties (Dependent)
        N       % frame dimension
        M       % frame metric (DDMatrix)
        Mu      % frame metric entry scale
    end

    properties (Hidden, SetAccess = protected)
        Kinds = struct()
        VectorFields = {}
        CacheStore = struct()
    end

    methods
        function obj = ProblemRecord(kinds, values, frame, tol, vectorFields)
            %PROBLEMRECORD ProblemRecord(kinds, values, frame = [], tol = [], vectorFields = {}).
            if nargin < 3, frame = []; end
            if nargin < 4, tol = []; end
            if nargin < 5, vectorFields = {}; end
            obj.Kinds = kinds;
            obj.Frame = frame;
            obj.Tol = tol;
            obj.VectorFields = cellstr(vectorFields);
            names = fieldnames(values);
            for k = 1:numel(names)
                obj.setField(names{k}, values.(names{k}));
            end
        end

        function n = get.N(obj)
            n = obj.Frame.Metric.Rows;
        end

        function m = get.M(obj)
            m = obj.Frame.Metric;
        end

        function mu = get.Mu(obj)
            mu = obj.Frame.MetricEntryScale;
        end

        function setField(obj, name, value)
            %SETFIELD Set field name (adding it when new), Python's attribute assignment.
            if ~isprop(obj, name)
                addprop(obj, name);
            end
            obj.(name) = value;
        end

        function v = getField(obj, name)
            %GETFIELD Value of field name (Python getattr).
            v = obj.(name);
        end

        function v = cached(obj, key, factory)
            %CACHED factory() computed once per record and key (key: a valid struct field name).
            if ~isfield(obj.CacheStore, key)
                obj.CacheStore.(key) = factory();
            end
            v = obj.CacheStore.(key);
        end

        % ------------------------------------------------------------ conversions

        function p = toProblem(obj, frame, tol)
            %TOPROBLEM The DD problem of this input record in frame (doubles converted exactly).
            C = nuga.validations.OracleCommon;
            names = fieldnames(obj.Kinds);
            out = struct();
            for k = 1:numel(names)
                name = names{k};
                kind = obj.Kinds.(name);
                v = obj.(name);
                switch kind
                    case C.FIXED
                        out.(name) = v;
                    case C.SCALAR
                        out.(name) = nuga.validations.DD.dd(double(v));
                    case C.PLUCKER
                        out.(name) = nuga.validations.DDMatrix.fromVector(double(v));
                    otherwise
                        out.(name) = nuga.validations.DDMatrix.fromReal(double(v));
                end
            end
            p = nuga.validations.ProblemRecord(obj.Kinds, out, frame, tol, obj.VectorFields);
        end

        function x = round(obj)
            %ROUND The input record a contestant receives: every DD field rounded to doubles.
            %   SKEW fields are made exactly skew (OracleCommon.skewReal); vector fields become
            %   columns, Plucker fields columns (row-major ravel).
            C = nuga.validations.OracleCommon;
            names = fieldnames(obj.Kinds);
            out = struct();
            for k = 1:numel(names)
                name = names{k};
                kind = obj.Kinds.(name);
                v = obj.(name);
                switch kind
                    case C.FIXED
                        out.(name) = v;
                    case C.SCALAR
                        out.(name) = double(v);
                    case C.PLUCKER
                        out.(name) = v.toRealVector();
                    case C.SKEW
                        out.(name) = nuga.validations.OracleCommon.skewReal(v.toReal());
                    otherwise
                        if any(strcmp(name, obj.VectorFields))
                            out.(name) = v.toRealVector();
                        else
                            out.(name) = v.toReal();
                        end
                end
            end
            x = nuga.validations.ProblemRecord(obj.Kinds, out, [], [], obj.VectorFields);
        end

        function p = mapProblem(obj, frame, columns, linear, skew, plucker, scalar, local)
            %MAPPROBLEM A record in frame with every non-FIXED field mapped by the function of its kind.
            %   local defaults to the identity.
            if nargin < 8 || isempty(local)
                local = @(x) x;
            end
            C = nuga.validations.OracleCommon;
            names = fieldnames(obj.Kinds);
            out = struct();
            for k = 1:numel(names)
                name = names{k};
                v = obj.(name);
                switch obj.Kinds.(name)
                    case C.FIXED
                        out.(name) = v;
                    case C.COLUMNS
                        out.(name) = columns(v);
                    case C.MAP
                        out.(name) = linear(v);
                    case C.SKEW
                        out.(name) = skew(v);
                    case C.PLUCKER
                        out.(name) = plucker(v);
                    case C.SCALAR
                        out.(name) = scalar(v);
                    case C.LOCAL
                        out.(name) = local(v);
                    otherwise
                        error('nuga:KeyError', '%s', obj.Kinds.(name));
                end
            end
            p = nuga.validations.ProblemRecord(obj.Kinds, out, frame, obj.Tol, obj.VectorFields);
        end

        function p = transport(obj, source, target, pluckerGrade)
            %TRANSPORT The problem in frame target: T*X (columns), T*X*T' (maps, skew), compound(T)*X (Plucker).
            if nargin < 4
                pluckerGrade = [];
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            t = source.transportTo(target);
            tt = t.transpose();
            kinds = struct2cell(obj.Kinds);
            if any(strcmp(nuga.validations.OracleCommon.PLUCKER, kinds))
                compound = nuga.validations.OracleKernels.compound(t, pluckerGrade);
                pluckerMap = @(x) compound * x;
            else
                pluckerMap = @(x) x;
            end
            p = obj.mapProblem(target, @(x) t * x, @(x) t * x * tt, @(x) t * x * tt, pluckerMap, @(s) s);
        end

        function p = perturb(obj, random, delta)
            %PERTURB Every entry times 1 + delta*(2u - 1), u uniform, drawn in Python's order.
            %   Entries are visited row by row; skew fields perturb their upper triangle (column
            %   by column) and mirror it; scalars are multiplied by one factor.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            one = nuga.validations.DD.ONE;
            entries = @(x) nuga.validations.ProblemRecord.perturbEntries(x, random, delta);
            p = obj.mapProblem(obj.Frame, entries, entries, ...
                @(c) nuga.validations.ProblemRecord.perturbSkew(c, random, delta), entries, ...
                @(s) s * (one + nuga.validations.DD.dd(delta * (2.0 * random.nextDouble() - 1.0))), entries);
        end
    end

    methods (Static, Hidden)
        function out = perturbEntries(x, random, delta)
            %PERTURBENTRIES Every entry of the DDMatrix x times its own factor (drawn row by row).
            if isempty(x.A)
                out = x;
                return;
            end
            u = nuga.validations.ProblemRecord.drawRowMajor(random, x.Rows, x.Columns);
            out = nuga.validations.DDMatrix.wrap(x.A .* (nuga.validations.DD.ONE + nuga.validations.DD.dd(delta * (2.0 * u - 1.0))), ...
                x.Rows, x.Columns);
        end

        function u = drawRowMajor(random, rows, cols)
            %DRAWROWMAJOR rows x cols uniform draws, filled row by row.
            u = zeros(rows, cols);
            for i = 1:rows
                for j = 1:cols
                    u(i, j) = random.nextDouble();
                end
            end
        end

        function out = perturbSkew(c, random, delta)
            %PERTURBSKEW Upper triangle of c times factors (drawn column by column), mirrored with a minus sign.
            n = c.Rows;
            m = c.Columns;
            u = zeros(n, m);
            mask = false(n, m);
            for j = 2:m
                for i = 1:j - 1
                    u(i, j) = random.nextDouble();
                    mask(i, j) = true;
                end
            end
            if ~any(mask(:))
                out = nuga.validations.DDMatrix(n, m);
                return;
            end
            factors = nuga.validations.DD.ONE + nuga.validations.DD.dd(delta * (2.0 * u - 1.0));
            upper = c.A .* factors;
            upper(~mask) = 0;
            out = nuga.validations.DDMatrix.wrap(upper - upper.', n, m);
        end
    end
end
