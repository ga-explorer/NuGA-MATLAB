classdef SubspacesAccuracyEvaluator < nuga.validations.AccuracyEvaluatorBase
    %SUBSPACESACCURACYEVALUATOR Oracle accuracy evaluator for the shared subspace (blade) API (port of validations/subspaces_oracle.py).
    %   Port of Subspaces/SubspacesAccuracyEvaluator.cs. WittSubspace, SylvesterSubspace and
    %   CanonicalSubspace are contestants on equal terms (EuclideanSubspace joins for the
    %   Euclidean metric), each scored against a double-double oracle (vpa,
    %   nuga.validations.DD) that works on blades as k-vectors (Plucker coordinates,
    %   nuga.validations.KVector): products are evaluated by their algebraic definitions,
    %   projections, reflections, factorisations and constrained solves by their defining
    %   linear algebra, and the Euclidean-geometry members by double-double trigonometry.
    %
    %   Needs the Symbolic Math Toolbox (the oracle); the nuga library never does.
    %
    %   e = nuga.validations.SubspacesAccuracyEvaluator(wittSpace, spaceName = '', trials = 200, seed = 42)
    %   e.run()                     % prints the report through e.Out
    %   e.failures()                % struct array (Operation, Contestant, Summary)
    %   e.replayTrial(name, trial)  % trial is 0-based, as in the report
    %   evaluators = nuga.validations.SubspacesAccuracyEvaluator.runFullBenchmarks(trials, seed, minDim, maxDim)
    %   bad = nuga.validations.SubspacesAccuracyEvaluator.cli('Trials', 50, 'Min', 2, 'Max', 6)
    %
    %   runFullBenchmarks and cli are MATLAB additions: subspaces_oracle.py has no
    %   run_full_benchmarks, so `python -m nuga.validations subspaces-oracle` fails with an
    %   AttributeError (PYTHON_FINDINGS.md). They follow SpacesAccuracyEvaluator.run_full_benchmarks.
    %
    %   Not ported (the Python port has no counterpart): ToVectorCopyToArray1D and the
    %   LinFloat64/XGa exports (ToVector2D/3D/4D/Nd, ToVGa*).
    %
    %   Problem fields (ProblemRecord, Python names in parentheses): Stratum, Qa, Wa, Qb, Wb,
    %   Qc, Wc, Qn, Wn, Qh, Wh, V, Normal, Local, InSpan (in_span), Map, X, S, T, Index, Seed.
    %   Index is a grade or a row count (no index shift); Stratum is 0-based.
    %
    %   Porting notes
    %   - The module functions of subspaces_oracle.py are Static methods (Hidden for the
    %     private _layout, _radd_vector and _rsub_vector, here layout, raddVector, rsubVector);
    %     atan2 is ddAtan2 and dd_ is ddOf (no shadowing of the builtin atan2 or of DD.dd).
    %     FULL, EXACT_LOSS and UNDECIDED are Constant properties; _KINDS and _VECTORS are the
    %     Hidden constants KINDS and VECTORS.
    %   - jacobiSvd returns the thin SVD with descending singular values computed by the
    %     symbolic engine's svd (vpa) instead of Python's one-sided Jacobi sweeps, which cost
    %     hundreds of engine calls each. The singular values agree to rounding; the singular
    %     vectors of a matrix are unique only up to sign (and to a rotation within repeated
    %     singular values), and every caller uses them invariantly (blades up to orientation,
    %     spans, the Karcher log/exp maps, the Slerp geodesic with its own orientation
    %     bookkeeping, the null vector of the total least squares). For an m x k matrix with
    %     m < k the missing singular values are 0 and the missing left vectors are zero columns
    %     (Python: values at the 1e-33 level). jacobiSingularValues gives sigma alone.
    %   - Python's indexer, len and iteration of a subspace (C# Item, Count, GetEnumerator)
    %     have no MATLAB overloads: the invokes read BasisMatrix(r, c) and basisVector(i)
    %     (1-based), SubspaceDimensions and the columns of BasisMatrix, and the covers name
    %     those members. Covers are MATLAB member names (operators: uplus, uminus, plus,
    %     minus, mtimes, mrdivide).
    %   - Determinants follow Python's mpmath det, which is 0 for a matrix its pivoted LU
    %     declares numerically singular (determinantOf; the Plucker minors in KVector.pluckerOf),
    %     and a DD division by zero raises nuga:ZeroDivisionError as mpmath does (factorTruth),
    %     where vpa would return Inf: in the wide-range stratum Python's oracle fails for
    %     FactorOutVector and FactorOutProjectionOfVector (a unit column next to a 1e56 column)
    %     and so does this port.
    %   - Quantities shared by several operations of one problem (the k-vectors of A, B and C,
    %     the Gram rank and determinant of A, the projectors on A and B, the principal angles,
    %     join and meet) are cached per problem record (ProblemRecord.cached): the oracle values
    %     are the ones Python computes again for each operation.

    properties (Constant)
        STRATA = {'generic', 'structured', 'wide-range'}
        FULL = 'Full'               % imageRank: full rank
        EXACT_LOSS = 'ExactLoss'    % imageRank: a column lost exactly
        UNDECIDED = 'Undecided'     % imageRank: rank undecided at the tolerance
    end

    properties (Constant, Hidden)
        KINDS = struct('Stratum', 'fixed', 'Qa', 'columns', 'Wa', 'scalar', 'Qb', 'columns', 'Wb', 'scalar', ...
            'Qc', 'columns', 'Wc', 'scalar', 'Qn', 'columns', 'Wn', 'scalar', 'Qh', 'columns', 'Wh', 'scalar', ...
            'V', 'columns', 'Normal', 'columns', 'Local', 'local', 'InSpan', 'columns', 'Map', 'map', ...
            'X', 'columns', 'S', 'scalar', 'T', 'fixed', 'Index', 'fixed', 'Seed', 'fixed')    % Python _KINDS
        VECTORS = {'V', 'Normal', 'Local', 'InSpan'}                                          % Python _VECTORS
    end

    properties (SetAccess = protected)
        WittSpace
        CanonicalSpace
        SylvesterSpace
        EuclideanSpace = []     % [] unless the metric is Euclidean
        WittFrame
        CanonicalFrame
        StartupNotes = {}
    end

    properties (Dependent)
        IsIndefinite            % positive and negative canonical metric entries
    end

    properties (Hidden, SetAccess = protected)
        Tol                     % nuga.validations.SubspaceTolerances (Python _tol)
        ContestantList = {}
        CatalogList = {}
    end

    methods (Static)
        function configs = getSpaces(minDim, maxDim)
            %GETSPACES The oracle configuration list (OracleCommon.getWittConfigurations).
            configs = nuga.validations.OracleCommon.getWittConfigurations(minDim, maxDim);
        end

        function evaluators = runFullBenchmarks(trials, seed, minDimensions, maxDimensions, csvPath, out)
            %RUNFULLBENCHMARKS Run every configuration of getSpaces(minDimensions, maxDimensions) (MATLAB addition).
            %   runFullBenchmarks(trials = 200, seed = 42, minDimensions = 2, maxDimensions = 7,
            %   csvPath = [], out = print): the run_full_benchmarks of SpacesAccuracyEvaluator;
            %   subspaces_oracle.py has none (see AccuracyEvaluatorBase.runOracleBenchmarks).
            if nargin < 1 || isempty(trials), trials = 200; end
            if nargin < 2 || isempty(seed), seed = 42; end
            if nargin < 3 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 4 || isempty(maxDimensions), maxDimensions = 7; end
            if nargin < 5, csvPath = []; end
            if nargin < 6, out = []; end
            evaluators = nuga.validations.AccuracyEvaluatorBase.runOracleBenchmarks( ...
                'nuga.validations.SubspacesAccuracyEvaluator', trials, seed, minDimensions, maxDimensions, csvPath, out);
        end

        function bad = cli(varargin)
            %CLI python -m nuga.validations subspaces-oracle (MATLAB addition): 'Trials' (1000), 'Seed' (42), 'Min' (2), 'Max' (8).
            %   Prints 'subspaces-oracle: N unexpected failures' and returns N (see
            %   AccuracyEvaluatorBase.oracleCli). The Python command fails (no run_full_benchmarks).
            bad = nuga.validations.AccuracyEvaluatorBase.oracleCli('nuga.validations.SubspacesAccuracyEvaluator', ...
                'subspaces-oracle', varargin{:});
        end
    end

    methods
        function obj = SubspacesAccuracyEvaluator(wittSpace, spaceName, trials, seed)
            %SUBSPACESACCURACYEVALUATOR SubspacesAccuracyEvaluator(wittSpace, spaceName = '', trials = 200, seed = 42).
            if nargin < 2 || isempty(spaceName), spaceName = ''; end
            if nargin < 3 || isempty(trials), trials = 200; end
            if nargin < 4 || isempty(seed), seed = 42; end
            obj@nuga.validations.AccuracyEvaluatorBase('Subspaces', ...
                nuga.validations.OracleCommon.configurationNameOf(wittSpace, spaceName), wittSpace.Dimensions, trials, seed);
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            obj.WittSpace = wittSpace;
            obj.CanonicalSpace = wittSpace.toCanonicalSpace();
            obj.SylvesterSpace = wittSpace.toSylvesterSpace();
            n = obj.Dimensions;
            identity = eye(n);
            wittMetric = nuga.validations.DDMatrix.fromReal(wittSpace.getMetricWeightedColumnVectors(identity));
            canonicalD = double(obj.CanonicalSpace.getMetricWeightedColumnVectors(identity));
            canonicalMetric = nuga.validations.DDMatrix.fromReal(canonicalD);
            hadamard = nuga.validations.OracleCommon.exactHadamard(double(wittSpace.getHadamardMatrix()));
            obj.WittFrame = nuga.validations.OracleFrame('Witt', wittMetric, nuga.validations.DDMatrix.identity(n));
            obj.CanonicalFrame = nuga.validations.OracleFrame('canonical', canonicalMetric, hadamard);
            obj.StartupNotes = {};
            d = nuga.validations.DDMatrix.relativeDistance(hadamard.transpose() * wittMetric * hadamard, canonicalMetric);
            if d > 1e-28
                obj.StartupNotes{end + 1} = sprintf('[%s] warning: Hᵀ·M_W·H differs from M_C by %.3E.', ...
                    obj.ConfigurationName, d);
            end
            diagonal = diag(canonicalD);
            positive = sum(diagonal > 0.0);
            negative = sum(diagonal < 0.0);
            t = wittSpace.Tolerances;
            obj.Tol = nuga.validations.SubspaceTolerances(t.Zero, t.Geometric, t.Equivalence, t.Rank, positive, negative);
            if logical(wittSpace.IsEuclidean) && obj.Tol.Euclidean
                obj.EuclideanSpace = wittSpace.toEuclideanSpace();
            else
                obj.EuclideanSpace = [];
            end
            obj.ContestantList = {
                nuga.validations.Contestant('Witt', 'W', obj.WittFrame, wittSpace), ...
                nuga.validations.Contestant('Sylvester', 'S', obj.WittFrame, obj.SylvesterSpace), ...
                nuga.validations.Contestant('Canonical', 'C', obj.CanonicalFrame, obj.CanonicalSpace)};
            if ~isempty(obj.EuclideanSpace)
                obj.ContestantList{end + 1} = nuga.validations.Contestant('Euclidean', 'E', obj.WittFrame, obj.EuclideanSpace);
            end
            obj.CatalogList = obj.buildCatalog();
        end

        function tf = get.IsIndefinite(obj)
            tf = obj.Tol.Positive > 0 && obj.Tol.Negative > 0;
        end

        function run(obj)
            %RUN Print the startup notes, then run the trials and print the report.
            for k = 1:numel(obj.StartupNotes)
                obj.Out(obj.StartupNotes{k});
            end
            run@nuga.validations.AccuracyEvaluatorBase(obj);
        end

        % ------------------------------------------------------------ generation

        function x = generate(obj, random, home, stratum)
            %GENERATE The trial input in the home frame for stratum 0 (generic), 1 (structured) or 2 (wide-range).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = obj.Dimensions;
            k = random.next(n + 1);
            if k == 0
                qa = nuga.validations.DDMatrix(n, 0);
                qb = nuga.validations.DDMatrix(n, 0);
            else
                qa = obj.randomBasis(random, k);
                qb = obj.randomBasis(random, k);
            end
            j = random.next(n + 1);
            if j == 0
                qc = nuga.validations.DDMatrix(n, 0);
            else
                qc = obj.randomBasis(random, j);
            end
            if stratum == 1
                kase = random.next(3);
                if kase == 0
                    qb = obj.nearBasis(random, qa);
                elseif kase == 1
                    if obj.IsIndefinite && k > 0 && k < n       % a null basis cannot span the space
                        qa = obj.nullBasis(random, home, k);
                    end
                elseif k > 0
                    inner = random.nextIn(1, k + 1);
                    qc = qa * nuga.validations.SubspacesAccuracyEvaluator.randomCoefficients(random, k, inner);
                    qc = qc.orthonormalize();
                end
            end
            kn = max(k, 1);
            if obj.IsIndefinite
                qn = obj.nullBasis(random, home, kn);
            else
                qn = obj.randomBasis(random, kn);
            end
            normalH = obj.uniformMatrix(random, 1);
            qh = normalH.append(nuga.validations.DDMatrix.identity(n)).orthonormalize().subColumns(2, n - 1);
            v = obj.uniformMatrix(random, 1);
            localValues = zeros(k, 1);
            for i = 1:k
                localValues(i) = 2.0 * random.nextDouble() - 1.0;
            end
            local = nuga.validations.DDMatrix.fromReal(localValues);
            if stratum == 2
                v = v.scale(nuga.validations.DD.dd(nuga.validations.SubspacesAccuracyEvaluator.wideScale(random, 60.0)));
                local = local.scale(nuga.validations.DD.dd(nuga.validations.SubspacesAccuracyEvaluator.wideScale(random, 60.0)));
            end
            inSpan = qa * local;
            values = struct();
            values.Stratum = stratum;
            values.Qa = qa.toReal();
            values.Wa = obj.weight(random, stratum);
            values.Qb = qb.toReal();
            values.Wb = obj.weight(random, stratum);
            values.Qc = qc.toReal();
            values.Wc = obj.weight(random, stratum);
            values.Qn = qn.toReal();
            values.Wn = nuga.validations.SubspacesAccuracyEvaluator.signedWeight(random);
            values.Qh = qh.toReal();
            values.Wh = nuga.validations.SubspacesAccuracyEvaluator.signedWeight(random);
            values.V = v.toRealVector();
            values.Normal = obj.genericVector(random, home, 0).toRealVector();
            if k == 0
                values.Local = zeros(0, 1);
                values.InSpan = zeros(n, 1);
            else
                values.Local = local.toRealVector();
                values.InSpan = inSpan.toRealVector();
            end
            values.Map = obj.uniformMatrix(random, n).toReal();
            values.X = obj.uniformMatrix(random, min(n, 3)).toReal();
            values.S = nuga.validations.SubspacesAccuracyEvaluator.signedWeight(random);
            values.T = 0.05 + 0.9 * random.nextDouble();
            values.Index = random.next(n + 1);
            values.Seed = random.next();
            x = nuga.validations.ProblemRecord(nuga.validations.SubspacesAccuracyEvaluator.KINDS, values, [], [], ...
                nuga.validations.SubspacesAccuracyEvaluator.VECTORS);
        end

        function p = toProblem(obj, x, frame)
            %TOPROBLEM x.toProblem(frame, Tol).
            p = x.toProblem(frame, obj.Tol);
        end

        function p = transport(~, p, source, target)
            %TRANSPORT p.transport(source, target).
            p = p.transport(source, target);
        end

        function x = round(~, p)
            %ROUND p.round().
            x = p.round();
        end

        function q = perturb(~, p, random, delta)
            %PERTURB p.perturb(random, delta).
            q = p.perturb(random, delta);
        end
    end

    methods (Hidden)
        function c = contestantsImpl(obj)
            %CONTESTANTSIMPL The representations under test (served by the property Contestants).
            c = obj.ContestantList;
        end

        function f = homeFramesImpl(obj)
            %HOMEFRAMESIMPL The coordinate frames in which problems are drawn (property HomeFrames).
            f = {obj.WittFrame, obj.CanonicalFrame};
        end

        function s = strataImpl(~)
            %STRATAIMPL Names of the problem strata (property Strata).
            s = nuga.validations.SubspacesAccuracyEvaluator.STRATA;
        end

        function c = catalogImpl(obj)
            %CATALOGIMPL The operation catalog (property Catalog).
            c = obj.CatalogList;
        end

        function t = coveredApiTypesImpl(~)
            %COVEREDAPITYPESIMPL Classes whose public methods the API coverage report counts.
            t = {'nuga.QuadraticSubspace'};
        end

        % ------------------------------------------------------------ generation helpers

        function out = uniformMatrix(obj, random, columns)
            %UNIFORMMATRIX n x columns DDMatrix of 2u - 1 draws, column by column (exact conversion).
            n = obj.Dimensions;
            values = zeros(n, columns);
            for j = 1:columns
                for i = 1:n
                    values(i, j) = 2.0 * random.nextDouble() - 1.0;
                end
            end
            out = nuga.validations.DDMatrix.fromReal(values);
        end

        function s = signedWideScale(~, random, maxExponent)
            %SIGNEDWIDESCALE +-wideScale (sign drawn first).
            if random.next(2) == 0
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            s = sgn * nuga.validations.SubspacesAccuracyEvaluator.wideScale(random, maxExponent);
        end

        function w = weight(obj, random, stratum)
            %WEIGHT A signed wide-range weight (stratum 2) or a signed weight of order one.
            if stratum == 2
                w = obj.signedWideScale(random, 20.0);
            else
                w = nuga.validations.SubspacesAccuracyEvaluator.signedWeight(random);
            end
        end

        function q = randomBasis(obj, random, k)
            %RANDOMBASIS An orthonormal n x k DDMatrix from uniform draws (100 attempts).
            for attempt = 1:100
                q = obj.uniformMatrix(random, k).orthonormalize();
                if q.Columns == k
                    return;
                end
            end
            error('nuga:RuntimeError', 'Could not draw a basis.');
        end

        function v = genericVector(obj, random, frame, sgn)
            %GENERICVECTOR A uniform vector with |<v, v>| / |v|^2 >= 0.1 and the requested sign (0: any).
            for attempt = 1:5000
                v = obj.uniformMatrix(random, 1);
                ratio = nuga.validations.SubspacesAccuracyEvaluator.normRatio(frame, v);
                if sgn ~= 0 && sign(ratio) ~= sgn
                    continue;
                end
                if abs(ratio) >= 0.1
                    return;
                end
            end
            error('nuga:RuntimeError', 'Could not draw a generic vector.');
        end

        function basis = nullBasis(obj, random, frame, k)
            %NULLBASIS An orthonormal basis of a k-blade containing a null vector u (an indefinite metric only).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            m = frame.Metric;
            a = obj.genericVector(random, frame, +1);
            b = obj.genericVector(random, frame, -1);
            qa = nuga.validations.OracleCommon.normSq(m, a);
            qb = nuga.validations.OracleCommon.normSq(m, b);
            ab = a.transpose() * (m * b);
            c = ab.A(1, 1);
            t = (-c + sqrt(c * c - qa * qb)) / qb;
            u = a + b.scale(t);
            mu = m * u;
            s = obj.uniformMatrix(random, 1);
            basis = u;
            ms = mu.transpose() * s;
            for i = 2:k
                r = obj.uniformMatrix(random, 1);
                mr = mu.transpose() * r;
                basis = basis.append(r - s.scale(mr.A(1, 1) / ms.A(1, 1)));
            end
            basis = basis.orthonormalize();
        end

        function q = nearBasis(obj, random, q)
            %NEARBASIS The span of q moved by a relative 1e-9 .. 1e-3 perturbation.
            if q.Columns == 0
                return;
            end
            sz = 10.0 ^ (-9.0 + 6.0 * random.nextDouble());
            q = orthonormalize(q + obj.uniformMatrix(random, q.Columns).scale(nuga.validations.DD.dd(sz)));
        end

        % ------------------------------------------------------------ invocation helpers

        function s = a(obj, k, x)
            %A Blade A of the contestant (Python _a).
            s = obj.sub(k, x.Qa, x.Wa);
        end

        function s = b(obj, k, x)
            %B Blade B (Python _b).
            s = obj.sub(k, x.Qb, x.Wb);
        end

        function s = c(obj, k, x)
            %C Blade C (Python _c).
            s = obj.sub(k, x.Qc, x.Wc);
        end

        function s = nullInternal(obj, k, x)
            %NULLINTERNAL The null blade (Python _null; null is a builtin).
            s = obj.sub(k, x.Qn, x.Wn);
        end

        function s = hyperplane(obj, k, x)
            %HYPERPLANE The hyperplane blade (Python _hyperplane).
            s = obj.sub(k, x.Qh, x.Wh);
        end

        function s = factorInternal(obj, k, x)
            %FACTORINTERNAL The unit blade of the first k - 1 columns of A (Python _factor; factor is a builtin).
            s = obj.sub(k, x.Qa(:, 1:max(size(x.Qa, 2) - 1, 0)), 1.0);
        end

        function s = scaled(obj, k, x, factor)
            %SCALED A with its weight times factor (Python _scaled).
            s = obj.sub(k, x.Qa, factor * x.Wa);
        end

        function s = reversed(~, k, x)
            %REVERSED A with its first basis vector negated (the scalar -Wa for grade 0) (Python _reversed).
            if size(x.Qa, 2) == 0
                s = k.Space.scalar(-x.Wa);
                return;
            end
            q = x.Qa;
            q(:, 1) = -q(:, 1);
            s = k.Space.subspace(q, x.Wa, true);
        end

        function v = blade(obj, s, unoriented)
            %BLADE BladeValue of a contestant's subspace (Python _blade).
            %   BladeValue.fromBasis(basisOf(s, n), dd(weight), unoriented), with the Plucker
            %   coordinates of KVector.pluckerOf.
            if nargin < 3
                unoriented = false;
            end
            basis = nuga.validations.OracleCommon.basisOf(s, obj.Dimensions);
            v = nuga.validations.BladeValue(basis.Rows, basis.Columns, nuga.validations.KVector.pluckerOf(basis, ...
                nuga.validations.DD.dd(double(s.Weight))), unoriented);
        end

        function v = spanOf(obj, s)
            %SPANOF SpanValue of a contestant's subspace (Python _span_of).
            v = nuga.validations.SpanValue(nuga.validations.OracleCommon.basisOf(s, obj.Dimensions), false);
        end

        function v = bladeList(obj, subspaces)
            %BLADELIST BladeListValue of a cell array of subspaces, unoriented (Python _blade_list).
            items = cell(1, numel(subspaces));
            for k = 1:numel(subspaces)
                items{k} = obj.blade(subspaces{k}, true);
            end
            v = nuga.validations.BladeListValue(items);
        end

        function catalog = buildCatalog(obj)
            %BUILDCATALOG The operations (a port of one long C# method; order and names as in Python).
            n = obj.Dimensions;
            ev = obj;
            DECISION = nuga.validations.OperationKind.DECISION;
            CONSISTENCY = nuga.validations.OperationKind.CONSISTENCY;
            CONSENSUS = nuga.validations.OperationKind.CONSENSUS;
            applies = nuga.validations.TextValue('');
            A = @(k, x) ev.a(k, x);
            B = @(k, x) ev.b(k, x);
            C = @(k, x) ev.c(k, x);
            bl = @(s) ev.blade(s);
            blu = @(s) ev.blade(s, true);
            num = @nuga.validations.OracleCommon.num;
            vec = @nuga.validations.OracleCommon.vec;
            mat = @nuga.validations.OracleCommon.mat;
            dec = @nuga.validations.OracleCommon.decision;
            flags = @nuga.validations.OracleCommon.flags;
            SV = @nuga.validations.ScalarValue;
            MV = @nuga.validations.MatrixValue;
            UV = @nuga.validations.UndefinedValue;
            TV = @nuga.validations.TextValue;
            dd = @nuga.validations.DD.dd;
            ONE = nuga.validations.DD.ONE;
            bt = @nuga.validations.SubspacesAccuracyEvaluator.bladeTruth;
            rs = @nuga.validations.SubspacesAccuracyEvaluator.reverseSign;
            ops = {};

            % ---- Data ------------------------------------------------------------------------
            ops{end + 1} = op('Data', 'Shape and counts', {'SpaceDimensions', 'SubspaceDimensions', ...
                'DualSubspaceDimensions', 'Grade', 'SubspaceDimensions', 'BaseSpace', 'BaseGrassmannSpace'}, ...
                @(k, x) shapeInvoke(A(k, x)), ...
                @(p) flags(p.N, gradeOf(p), p.N - gradeOf(p), gradeOf(p), gradeOf(p), p.N, p.N), CONSISTENCY);
            ops{end + 1} = op('Data', 'Tolerances', {'Tolerances'}, @(k, x) tolInvoke(A(k, x)), ...
                @(p) flags(p.Tol.Zero, p.Tol.Geometric, p.Tol.Equivalence, p.Tol.Rank), CONSISTENCY);
            ops{end + 1} = op('Data', 'Weights', {'Weight', 'AbsWeight', 'BaseGrassmannSubspace'}, ...
                @(k, x) weightsInvoke(A(k, x)), ...
                @(p) flags(hiOf(p.Wa), abs(hiOf(p.Wa)), hiOf(p.Wa)), CONSISTENCY);
            ops{end + 1} = op('Data', 'Grade and weight flags', {'isScalar', 'isVector', 'isBivector', ...
                'isTrivector', 'isOfGrade', 'isZero', 'isNearZero', 'isNearUnitWeight'}, ...
                @(k, x) gradeFlagsInvoke(A(k, x), x), @gradeFlagsTruth, CONSISTENCY);
            ops{end + 1} = op('Data', 'IsValid', {'isValid'}, ...
                @(k, x) flags(A(k, x).isValid(), A(k, x).isValid(1e-6)), @(p) flags(true, true), CONSISTENCY);
            ops{end + 1} = op('Data', 'WeightedMetricGramMatrix', {'WeightedMetricGramMatrix'}, ...
                @(k, x) mat(A(k, x).WeightedMetricGramMatrix), @weightedGramTruth);
            ops{end + 1} = op('Data', 'MetricGramMatrixDeterminant', {'MetricGramMatrixDeterminant'}, ...
                @(k, x) nuga.validations.SubspacesAccuracyEvaluator.determinantValue(A(k, x).MetricGramMatrixDeterminant), ...
                @(p) SV(gramDetA(p), gramScale(p, gradeOf(p))));
            ops{end + 1} = op('Data', 'MetricGramRank', {'MetricGramRank'}, @(k, x) flags(A(k, x).MetricGramRank), ...
                @gramRankTruth, CONSISTENCY);
            ops{end + 1} = op('Data', 'IsNull', {'isNull'}, @(k, x) dec(A(k, x).isNull()), ...
                @(p) nullDecision(p, p.Qa), DECISION);
            ops{end + 1} = op('Data', 'IsNull (null blade)', {'isNull'}, @(k, x) dec(ev.nullInternal(k, x).isNull()), ...
                @(p) nullDecision(p, p.Qn), DECISION);
            ops{end + 1} = op('Data', 'MetricVolume', {'metricVolume'}, @(k, x) num(A(k, x).metricVolume()), ...
                @metricVolumeTruth);

            % ---- Index-defined data ----------------------------------------------------------
            ops{end + 1} = op('Index-defined', 'Indexers', {'BasisMatrix', 'basisVector'}, ...
                @(k, x) indexersInvoke(A(k, x), x, n), @(p) qaTimes(p, 2), CONSISTENCY);
            ops{end + 1} = op('Index-defined', 'BasisVector, BasisVectors and GetEnumerator', ...
                {'basisVector', 'basisVectors', 'BasisMatrix'}, @(k, x) basisVectorsInvoke(A(k, x), x), ...
                @(p) qaTimes(p, 3), CONSISTENCY);
            ops{end + 1} = op('Index-defined', 'GetBasisMatrix and GetWeightedBasisMatrix', ...
                {'getBasisMatrix', 'getWeightedBasisMatrix'}, @(k, x) basisMatrixInvoke(A(k, x)), ...
                @basisMatrixTruth, CONSISTENCY);
            ops{end + 1} = op('Index-defined', 'Clone and WithWeight', {'clone', 'withWeight'}, ...
                @(k, x) nuga.validations.StorageValue([rawOf(A(k, x).clone()); rawOf(A(k, x).withWeight(x.S))]), ...
                @(p) nuga.validations.StorageValue([rawTruthOf(p.Qa, hiOf(p.Wa)); rawTruthOf(p.Qa, hiOf(p.S))]), ...
                CONSISTENCY);
            ops{end + 1} = op('Index-defined', 'SetSpace (all representations, with and without weight)', ...
                {'setSpace'}, @(k, x) setSpaceInvoke(ev, A(k, x), x), @(p) setSpaceTruth(p, 3), CONSISTENCY);
            if ~isempty(obj.EuclideanSpace)
                es = obj.EuclideanSpace;
                ops{end + 1} = op('Index-defined', 'SetSpace (Euclidean, with and without weight)', {'setSpace'}, ...
                    @(k, x) nuga.validations.StorageValue([rawOf(A(k, x).setSpace(es)); rawOf(A(k, x).setSpace(es, x.S))]), ...
                    @(p) setSpaceTruth(p, 1), CONSISTENCY);
            end
            ops{end + 1} = op('Index-defined', 'ToVector', {'toVector'}, @(k, x) vec(A(k, x).toVector()), @vectorTruth);
            ops{end + 1} = op('Index-defined', 'ToVectorAsArray1D', {'toVectorAsArray1d'}, ...
                @(k, x) vec(double(A(k, x).toVectorAsArray1d())), @vectorTruth);
            ops{end + 1} = op('Index-defined', 'GetBivectorMatrix', {'getBivectorMatrix'}, ...
                @(k, x) mat(A(k, x).getBivectorMatrix()), @bivectorMatrixTruth);
            ops{end + 1} = op('Index-defined', 'SpanningVectors', {'spanningVectors'}, ...
                @(k, x) MV(nuga.validations.DDMatrix.fromReal(reshape(double(A(k, x).spanningVectors()), n, []))), ...
                @spanningTruth);
            ops{end + 1} = op('Index-defined', 'BasisVectorsAsSubspaces', {'basisVectorsAsSubspaces'}, ...
                @(k, x) ev.bladeList(A(k, x).basisVectorsAsSubspaces()), @basisSubspacesTruth);
            ops{end + 1} = op('Index-defined', 'SpanningVectorsAsSubspaces', {'spanningVectorsAsSubspaces'}, ...
                @(k, x) ev.bladeList(A(k, x).spanningVectorsAsSubspaces()), @spanningSubspacesTruth);
            ops{end + 1} = op('Index-defined', 'GetGaBasisScalarDictionary', {'getGaBasisScalarDictionary'}, ...
                @(k, x) dictionaryValue(A(k, x).getGaBasisScalarDictionary(1.0), size(x.Qa, 2), n), ...
                @(p) dictionaryTruth(p, ONE));
            ops{end + 1} = op('Index-defined', 'GetGaBasisScalarDictionary (scaled)', {'getGaBasisScalarDictionary'}, ...
                @(k, x) dictionaryValue(A(k, x).getGaBasisScalarDictionary(x.S), size(x.Qa, 2), n), ...
                @(p) dictionaryTruth(p, p.S));
            labels = arrayfun(@(i) sprintf('b%d', i), 1:n, 'UniformOutput', false);
            ops{end + 1} = op('Index-defined', 'ToGaText', {'toGaText', 'toString'}, ...
                @(k, x) TV([char(A(k, x).toGaText([])), '|', char(A(k, x).toString())]), @(p) applies, CONSENSUS);
            ops{end + 1} = op('Index-defined', 'ToGaText (labels)', {'toGaText'}, ...
                @(k, x) TV(char(A(k, x).toGaText(labels))), @(p) applies, CONSENSUS);
            ops{end + 1} = op('Index-defined', 'ToGaLaTeX', {'toGaLatex'}, ...
                @(k, x) TV(char(A(k, x).toGaLatex([]))), @(p) applies, CONSENSUS);
            ops{end + 1} = op('Index-defined', 'ToGaLaTeX (labels)', {'toGaLatex'}, ...
                @(k, x) TV(char(A(k, x).toGaLatex(labels))), @(p) applies, CONSENSUS);
            ops{end + 1} = op('Index-defined', 'RandomizeBasis', {'randomizeBasis'}, ...
                @(k, x) bl(A(k, x).randomizeBasis(nuga.validations.OracleCommon.rng(x.Seed), false)), ...
                @(p) bt(kvA(p), absf(p.Wa)));
            ops{end + 1} = op('Index-defined', 'RandomizeBasis (orientation ignored)', {'randomizeBasis'}, ...
                @(k, x) blu(A(k, x).randomizeBasis(nuga.validations.OracleCommon.rng(x.Seed), true)), ...
                @(p) bt(kvA(p), absf(p.Wa), true));
            ops{end + 1} = op('Index-defined', 'FilterBasisVectors', {'filterBasisVectors'}, ...
                @(k, x) bl(A(k, x).filterBasisVectors(@(v) v(1) > 0.0)), @filterTruth);

            % ---- Invariants ------------------------------------------------------------------
            ops{end + 1} = op('Invariants', 'MagnitudeSquared', {'magnitudeSquared'}, ...
                @(k, x) num(A(k, x).magnitudeSquared()), ...
                @(p) SV(magSq(p), absf(p.Wa) ^ 2 * gramScale(p, gradeOf(p))));
            ops{end + 1} = op('Invariants', 'Magnitude', {'magnitude'}, @(k, x) num(A(k, x).magnitude()), ...
                @(p) SV(sqrt(abs(magSq(p)))));
            ops{end + 1} = op('Invariants', 'Squared', {'squared'}, @(k, x) num(A(k, x).squared()), ...
                @(p) SV(magSq(p) * rs(gradeOf(p)), absf(p.Wa) ^ 2 * gramScale(p, gradeOf(p))));
            ops{end + 1} = op('Invariants', 'HermitianNormSquared', {'hermitianNormSquared'}, ...
                @(k, x) num(A(k, x).hermitianNormSquared()), ...
                @(p) SV(abs(magSq(p)), absf(p.Wa) ^ 2 * gramScale(p, gradeOf(p))));
            ops{end + 1} = op('Invariants', 'HermitianNorm', {'hermitianNorm'}, @(k, x) num(A(k, x).hermitianNorm()), ...
                @(p) SV(sqrt(abs(magSq(p)))));
            ops{end + 1} = op('Invariants', 'PseudoscalarScalingFactor', {'pseudoscalarScalingFactor'}, ...
                @(k, x) num(A(k, x).pseudoscalarScalingFactor()), @pseudoscalarFactorTruth);
            ops{end + 1} = op('Invariants', 'PseudoscalarOrientation', {'pseudoscalarOrientation'}, ...
                @(k, x) SV(dd(sign(double(A(k, x).pseudoscalarOrientation())))), @pseudoscalarOrientationTruth);
            ops{end + 1} = op('Invariants', 'InnerProduct (same grade)', {'innerProduct'}, ...
                @(k, x) num(A(k, x).innerProduct(B(k, x))), ...
                @(p) SV(dd(rs(gradeOf(p))) * p.Wa * p.Wb * crossDet(p, p.Qb), ...
                absf(p.Wa) * absf(p.Wb) * gramScale(p, gradeOf(p))));
            ops{end + 1} = op('Invariants', 'InnerProduct (other grade)', {'innerProduct'}, ...
                @(k, x) num(A(k, x).innerProduct(C(k, x))), @innerOtherTruth);
            ops{end + 1} = op('Invariants', 'GetVolumeContractionFactor', {'getVolumeContractionFactor'}, ...
                @(k, x) num(A(k, x).getVolumeContractionFactor(B(k, x))), @(p) volumeTruth(p, false));
            ops{end + 1} = op('Invariants', 'GetEffectiveVolumeContractionFactor', ...
                {'getEffectiveVolumeContractionFactor'}, ...
                @(k, x) num(A(k, x).getEffectiveVolumeContractionFactor(B(k, x))), @(p) volumeTruth(p, true));
            ops{end + 1} = op('Invariants', 'GetVolumeOverlap', {'getVolumeOverlap'}, ...
                @(k, x) num(A(k, x).getVolumeOverlap(B(k, x))), @volumeOverlapTruth);
            ops{end + 1} = op('Invariants', 'GetBladeDistance (same grade)', {'getBladeDistance'}, ...
                @(k, x) num(A(k, x).getBladeDistance(B(k, x))), @bladeDistanceTruth);
            ops{end + 1} = op('Invariants', 'GetBladeDistance (other grade)', {'getBladeDistance'}, ...
                @(k, x) num(A(k, x).getBladeDistance(C(k, x))), @bladeDistanceOtherTruth);
            ops{end + 1} = op('Invariants', 'GetRelativeScale (reversed)', {'getRelativeScale'}, ...
                @(k, x) num(A(k, x).getRelativeScale(ev.reversed(k, x))), ...
                @(p) relativeScaleTruth(p, qReversed(p), wReversed(p)));
            ops{end + 1} = op('Invariants', 'GetRelativeScale (scaled by −2)', {'getRelativeScale'}, ...
                @(k, x) num(A(k, x).getRelativeScale(ev.scaled(k, x, -2.0))), ...
                @(p) relativeScaleTruth(p, p.Qa, dd(-2.0) * p.Wa));
            ops{end + 1} = op('Invariants', 'GetRelativeScale (other blade)', {'getRelativeScale'}, ...
                @(k, x) num(A(k, x).getRelativeScale(B(k, x))), @(p) relativeScaleTruth(p, p.Qb, p.Wb));

            % ---- Angles ----------------------------------------------------------------------
            ops{end + 1} = op('Angles', 'GetPrincipalAngles', {'getPrincipalAngles'}, ...
                @(k, x) vec(A(k, x).getPrincipalAngles(B(k, x))), @principalAnglesTruth);
            ops{end + 1} = op('Angles', 'GetChordalDistance', {'getChordalDistance'}, ...
                @(k, x) num(A(k, x).getChordalDistance(B(k, x))), @(p) angleTruth(p, 'chordal'));
            ops{end + 1} = op('Angles', 'GetGapDistance', {'getGapDistance'}, ...
                @(k, x) num(A(k, x).getGapDistance(B(k, x))), @(p) angleTruth(p, 'gap'));
            ops{end + 1} = op('Angles', 'GetGeodesicDistance', {'getGeodesicDistance'}, ...
                @(k, x) num(A(k, x).getGeodesicDistance(B(k, x))), @(p) angleTruth(p, 'geodesic'));
            ops{end + 1} = op('Angles', 'GetFrechetVariance', {'getFrechetVariance'}, ...
                @(k, x) num(A(k, x).getFrechetVariance({B(k, x), ev.scaled(k, x, -2.0)})), @(p) angleTruth(p, 'frechet'));

            % ---- Predicates ------------------------------------------------------------------
            ops{end + 1} = op('Predicates', 'IsSameSpan (other blade)', {'isSameSpan'}, ...
                @(k, x) dec(A(k, x).isSameSpan(B(k, x))), @(p) spanDecision(p, p.Qb), DECISION);
            ops{end + 1} = op('Predicates', 'IsSameSpan (scaled)', {'isSameSpan'}, ...
                @(k, x) dec(A(k, x).isSameSpan(ev.scaled(k, x, -2.0))), @(p) spanDecision(p, p.Qa), DECISION);
            ops{end + 1} = op('Predicates', 'IsSameOrientedSpan (reversed)', {'isSameOrientedSpan'}, ...
                @(k, x) dec(A(k, x).isSameOrientedSpan(ev.reversed(k, x))), ...
                @(p) sameOriented(p, qReversed(p), wReversed(p)), DECISION);
            ops{end + 1} = op('Predicates', 'IsSameOrientedSpan (scaled by 3)', {'isSameOrientedSpan'}, ...
                @(k, x) dec(A(k, x).isSameOrientedSpan(ev.scaled(k, x, 3.0))), ...
                @(p) sameOriented(p, p.Qa, dd(3.0) * p.Wa), DECISION);
            ops{end + 1} = op('Predicates', 'IsSameOrientedSpan (other blade)', {'isSameOrientedSpan'}, ...
                @(k, x) dec(A(k, x).isSameOrientedSpan(B(k, x))), @(p) sameOriented(p, p.Qb, p.Wb), DECISION);
            ops{end + 1} = op('Predicates', 'IsSameSubspace (clone)', {'isSameSubspace'}, ...
                @(k, x) dec(A(k, x).isSameSubspace(ev.scaled(k, x, 1.0))), @(p) sameSubspace(p, p.Qa, p.Wa), DECISION);
            ops{end + 1} = op('Predicates', 'IsSameSubspace (scaled by −2)', {'isSameSubspace'}, ...
                @(k, x) dec(A(k, x).isSameSubspace(ev.scaled(k, x, -2.0))), ...
                @(p) sameSubspace(p, p.Qa, dd(-2.0) * p.Wa), DECISION);
            ops{end + 1} = op('Predicates', 'IsNegativeSubspace (reversed)', {'isNegativeSubspace'}, ...
                @(k, x) dec(A(k, x).isNegativeSubspace(ev.reversed(k, x))), ...
                @(p) relativeScaleDecision(p, qReversed(p), wReversed(p), true), DECISION);
            ops{end + 1} = op('Predicates', 'IsNegativeSubspace (scaled by −2)', {'isNegativeSubspace'}, ...
                @(k, x) dec(A(k, x).isNegativeSubspace(ev.scaled(k, x, -2.0))), ...
                @(p) relativeScaleDecision(p, p.Qa, dd(-2.0) * p.Wa, true), DECISION);
            ops{end + 1} = op('Predicates', 'IsSameUnorientedSubspace (reversed)', {'isSameUnorientedSubspace'}, ...
                @(k, x) dec(A(k, x).isSameUnorientedSubspace(ev.reversed(k, x))), ...
                @(p) relativeScaleDecision(p, qReversed(p), wReversed(p), false), DECISION);
            ops{end + 1} = op('Predicates', 'IsSameUnorientedSubspace (other blade)', {'isSameUnorientedSubspace'}, ...
                @(k, x) dec(A(k, x).isSameUnorientedSubspace(B(k, x))), ...
                @(p) relativeScaleDecision(p, p.Qb, p.Wb, false), DECISION);
            ops{end + 1} = op('Predicates', 'IsOrthogonalTo', {'isOrthogonalTo'}, ...
                @(k, x) dec(A(k, x).isOrthogonalTo(C(k, x))), @orthogonalTruth, DECISION);
            ops{end + 1} = op('Predicates', 'IsIsoclinicTo', {'isIsoclinicTo'}, ...
                @(k, x) dec(A(k, x).isIsoclinicTo(B(k, x))), @isoclinicTruth, DECISION);
            ops{end + 1} = op('Predicates', 'Contains (factor of A)', {'contains'}, ...
                @(k, x) dec(A(k, x).contains(ev.factorInternal(k, x))), @(p) containsDecision(p, qFactor(p)), DECISION);
            ops{end + 1} = op('Predicates', 'Contains (other blade)', {'contains'}, ...
                @(k, x) dec(A(k, x).contains(C(k, x))), @containsC, DECISION);
            ops{end + 1} = op('Predicates', 'ContainsVector (in the span)', {'containsVector'}, ...
                @(k, x) dec(A(k, x).containsVector(x.InSpan)), @(p) containsVectorDecision(p, p.InSpan), DECISION);
            ops{end + 1} = op('Predicates', 'ContainsVector (ambient)', {'containsVector'}, ...
                @(k, x) dec(A(k, x).containsVector(x.V)), @(p) containsVectorDecision(p, p.V), DECISION);

            % ---- Products --------------------------------------------------------------------
            ops{end + 1} = op('Products', 'GaOp', {'gaOp'}, @(k, x) bl(A(k, x).gaOp(C(k, x))), @wedgeTruth);
            ops{end + 1} = op('Products', 'DirectSum', {'directSum'}, @(k, x) bl(A(k, x).directSum(C(k, x))), @wedgeTruth);
            ops{end + 1} = op('Products', 'DirectSum (two operands)', {'directSum'}, ...
                @(k, x) bl(A(k, x).directSum(C(k, x), B(k, x))), @directSumTwoTruth);
            ops{end + 1} = op('Products', 'GaSp', {'gaSp'}, @(k, x) bl(A(k, x).gaSp(B(k, x))), ...
                @(p) bt(nuga.validations.KVector.scalar(p.N, dd(rs(gradeOf(p))) * p.Wa * p.Wb * crossDet(p, p.Qb)), ...
                absf(p.Wa) * absf(p.Wb) * gramScale(p, gradeOf(p))));
            ops{end + 1} = op('Products', 'LeftContraction', {'leftContraction'}, ...
                @(k, x) bl(A(k, x).leftContraction(C(k, x))), @leftTruth);
            ops{end + 1} = op('Products', 'GaLcp', {'gaLcp'}, @(k, x) bl(A(k, x).gaLcp(C(k, x))), @leftTruth);
            ops{end + 1} = op('Products', 'LeftContraction (same grade)', {'leftContraction'}, ...
                @(k, x) bl(A(k, x).leftContraction(B(k, x))), ...
                @(p) bt(nuga.validations.SubspacesAccuracyEvaluator.leftContraction(p.M, p.Qa, p.Wa, kvB(p)), ...
                absf(p.Wa) * absf(p.Wb) * gramScale(p, gradeOf(p))));
            ops{end + 1} = op('Products', 'RightContraction', {'rightContraction'}, ...
                @(k, x) bl(A(k, x).rightContraction(C(k, x))), @rightTruth);
            ops{end + 1} = op('Products', 'GaRcp', {'gaRcp'}, @(k, x) bl(A(k, x).gaRcp(C(k, x))), @rightTruth);
            ops{end + 1} = op('Products', 'SymmetricInnerProduct', {'symmetricInnerProduct'}, ...
                @(k, x) bl(A(k, x).symmetricInnerProduct(C(k, x))), @symmetricTruth);
            ops{end + 1} = op('Products', 'GaFdp', {'gaFdp'}, @(k, x) bl(A(k, x).gaFdp(C(k, x))), @symmetricTruth);
            ops{end + 1} = op('Products', 'VectorLeftContraction', {'vectorLeftContraction'}, ...
                @(k, x) bl(A(k, x).vectorLeftContraction(x.V)), @(p) vectorContractionTruth(p, false));
            ops{end + 1} = op('Products', 'VectorRightContraction', {'vectorRightContraction'}, ...
                @(k, x) bl(A(k, x).vectorRightContraction(x.V)), @(p) vectorContractionTruth(p, true));
            ops{end + 1} = op('Products', 'GaReverse', {'gaReverse'}, @(k, x) bl(A(k, x).gaReverse(x.S)), ...
                @(p) signedA(p, dd(rs(gradeOf(p))) * p.S));
            ops{end + 1} = op('Products', 'GaGradeInvolution', {'gaGradeInvolution'}, ...
                @(k, x) bl(A(k, x).gaGradeInvolution(x.S)), @(p) signedA(p, dd(parity(gradeOf(p))) * p.S));
            ops{end + 1} = op('Products', 'GaCliffordConjugate', {'gaCliffordConjugate'}, ...
                @(k, x) bl(A(k, x).gaCliffordConjugate(x.S)), ...
                @(p) signedA(p, dd(parity(gradeOf(p) * (gradeOf(p) + 1) / 2)) * p.S));
            ops{end + 1} = op('Products', 'GaHermitianConjugate', {'gaHermitianConjugate'}, ...
                @(k, x) bl(A(k, x).gaHermitianConjugate(x.S)), @hermitianConjugateTruth);
            ops{end + 1} = op('Products', 'GaInverse', {'gaInverse'}, @(k, x) bl(A(k, x).gaInverse(x.S)), ...
                @(p) inverseTruth(p, p.S));
            ops{end + 1} = op('Products', 'GetReciprocalSubspace', {'getReciprocalSubspace'}, ...
                @(k, x) bl(A(k, x).getReciprocalSubspace()), @(p) inverseTruth(p, ONE));
            ops{end + 1} = op('Products', 'GaHermitianInverse', {'gaHermitianInverse'}, ...
                @(k, x) bl(A(k, x).gaHermitianInverse(x.S)), @hermitianInverseTruth);
            ops{end + 1} = op('Products', 'GaExp (scalar part)', {'gaExp'}, @(k, x) num(gaExpPart(A(k, x), 1)), ...
                @(p) expTruth(p, 1));
            ops{end + 1} = op('Products', 'GaExp (bivector part)', {'gaExp'}, @(k, x) bl(gaExpPart(A(k, x), 2)), ...
                @(p) expTruth(p, 2));

            % ---- Duals -----------------------------------------------------------------------
            ops{end + 1} = op('Duals', 'GaUndual', {'gaUndual'}, @(k, x) bl(A(k, x).gaUndual(x.S)), ...
                @(p) bt(nuga.validations.SubspacesAccuracyEvaluator.contractOntoPseudoscalar(p.M, p.Qa, p.Wa).scale(p.S), ...
                dualScale(p)));
            ops{end + 1} = op('Duals', 'GaDual', {'gaDual'}, @(k, x) bl(A(k, x).gaDual(x.S)), @dualTruth);
            ops{end + 1} = op('Duals', 'HodgeDual', {'hodgeDual'}, @(k, x) bl(A(k, x).hodgeDual(x.S)), ...
                @(p) bt(nuga.validations.SubspacesAccuracyEvaluator.hodgeDual(p.Qa, p.Wa).scale(p.S), dualScale(p)));
            ops{end + 1} = op('Duals', 'HodgeUndual', {'hodgeUndual'}, @(k, x) bl(A(k, x).hodgeUndual(x.S)), ...
                @hodgeUndualTruth);
            ops{end + 1} = op('Duals', 'GetHodgeDualData', {'getHodgeDualData'}, @(k, x) hodgeDataInvoke(A(k, x), n), ...
                @(p) bt(nuga.validations.SubspacesAccuracyEvaluator.hodgeDual(p.Qa, p.Wa), absf(p.Wa)));
            ops{end + 1} = op('Duals', 'GetEuclideanOrientedHyperplaneNormal', {'getEuclideanOrientedHyperplaneNormal'}, ...
                @(k, x) vec(ev.hyperplane(k, x).getEuclideanOrientedHyperplaneNormal()), @hyperplaneNormalTruth);
            ops{end + 1} = op('Duals', 'GetEuclideanOrientedHyperplaneNormal (not a hyperplane)', ...
                {'getEuclideanOrientedHyperplaneNormal'}, @(k, x) vec(A(k, x).getEuclideanOrientedHyperplaneNormal()), ...
                @notHyperplaneTruth);
            ops{end + 1} = op('Duals', 'Complement', {'complement'}, @(k, x) bl(A(k, x).complement(x.S)), @complementTruth);

            % ---- Join and meet ---------------------------------------------------------------
            ops{end + 1} = op('Join and meet', 'Join', {'join', 'union'}, @(k, x) blu(A(k, x).join(B(k, x))), @joinTruth);
            ops{end + 1} = op('Join and meet', 'Union', {'union'}, @(k, x) blu(A(k, x).union(B(k, x))), @joinTruth);
            ops{end + 1} = op('Join and meet', 'Meet', {'meet'}, @(k, x) blu(A(k, x).meet(B(k, x))), @meetTruth);
            ops{end + 1} = op('Join and meet', 'Intersection', {'intersection'}, ...
                @(k, x) blu(A(k, x).intersection(B(k, x))), @meetTruth);
            ops{end + 1} = op('Join and meet', 'SymmetricDifference', {'symmetricDifference'}, ...
                @(k, x) blu(A(k, x).symmetricDifference(B(k, x))), @symmetricDifferenceTruth);

            % ---- Projections -----------------------------------------------------------------
            ops{end + 1} = op('Projections', 'ProjectVector', {'projectVector'}, ...
                @(k, x) vec(A(k, x).projectVector(x.V)), @(p) withProjector(p, @(pr) MV(pr * p.V, p.V.Norm)));
            ops{end + 1} = op('Projections', 'RejectVector', {'rejectVector'}, ...
                @(k, x) vec(A(k, x).rejectVector(x.V)), @rejectTruth);
            ops{end + 1} = op('Projections', 'ProjectColumnVectors', {'projectColumnVectors'}, ...
                @(k, x) mat(A(k, x).projectColumnVectors(x.X)), @(p) withProjector(p, @(pr) MV(pr * p.X, p.X.Norm)));
            ops{end + 1} = op('Projections', 'GetProjectionMatrix', {'getProjectionMatrix'}, ...
                @(k, x) mat(A(k, x).getProjectionMatrix()), @(p) withProjector(p, @(pr) MV(pr, sqrt(p.N))));
            ops{end + 1} = op('Projections', 'ReflectVector', {'reflectVector'}, ...
                @(k, x) vec(A(k, x).reflectVector(x.V)), ...
                @(p) withProjector(p, @(pr) MV(scale(pr * p.V, dd(2.0)) - p.V, p.V.Norm)));
            ops{end + 1} = op('Projections', 'ReflectColumnVectors', {'reflectColumnVectors'}, ...
                @(k, x) mat(A(k, x).reflectColumnVectors(x.X)), ...
                @(p) withProjector(p, @(pr) MV(scale(pr * p.X, dd(2.0)) - p.X, p.X.Norm)));
            ops{end + 1} = op('Projections', 'GetReflectionMatrix', {'getReflectionMatrix'}, ...
                @(k, x) mat(A(k, x).getReflectionMatrix()), ...
                @(p) withProjector(p, @(pr) MV(pr.scale(dd(2.0)) - nuga.validations.DDMatrix.identity(p.N), sqrt(p.N))));
            rankTol = obj.Tol.Rank;
            ops{end + 1} = op('Projections', 'ProjectSubspace', {'projectSubspace'}, ...
                @(k, x) bl(A(k, x).projectSubspace(B(k, x))), ...
                @(p) mappedTruth(projectorA(p), p.Qb, p.Wb, rankTol));
            ops{end + 1} = op('Projections', 'RejectSubspace', {'rejectSubspace'}, ...
                @(k, x) bl(A(k, x).rejectSubspace(B(k, x))), ...
                @(p) mappedTruth(complementOf(projectorA(p), p.N), p.Qb, p.Wb, rankTol));
            ops{end + 1} = op('Projections', 'ReflectSubspace', {'reflectSubspace'}, ...
                @(k, x) bl(A(k, x).reflectSubspace(B(k, x))), ...
                @(p) mappedTruth(reflectionOf(projectorA(p), p.N), p.Qb, p.Wb, rankTol));
            ops{end + 1} = op('Projections', 'ReflectInSubspace', {'reflectInSubspace'}, ...
                @(k, x) bl(A(k, x).reflectInSubspace(B(k, x))), @(p) mirrorTruth(p, 1, rankTol));
            ops{end + 1} = op('Projections', 'OpnsReflectInOpnsSubspace', {'opnsReflectInOpnsSubspace'}, ...
                @(k, x) bl(A(k, x).opnsReflectInOpnsSubspace(B(k, x))), @(p) mirrorTruth(p, 1, rankTol));
            ops{end + 1} = op('Projections', 'OpnsReflectInIpnsSubspace', {'opnsReflectInIpnsSubspace'}, ...
                @(k, x) bl(A(k, x).opnsReflectInIpnsSubspace(B(k, x))), ...
                @(p) mirrorTruth(p, parity(gradeOf(p)), rankTol));
            ops{end + 1} = op('Projections', 'IpnsReflectInOpnsSubspace', {'ipnsReflectInOpnsSubspace'}, ...
                @(k, x) bl(A(k, x).ipnsReflectInOpnsSubspace(B(k, x))), ...
                @(p) mirrorTruth(p, parity(p.Qb.Columns + p.N), rankTol));
            ops{end + 1} = op('Projections', 'IpnsReflectInIpnsSubspace', {'ipnsReflectInIpnsSubspace'}, ...
                @(k, x) bl(A(k, x).ipnsReflectInIpnsSubspace(B(k, x))), ...
                @(p) mirrorTruth(p, parity(p.Qb.Columns + gradeOf(p)), rankTol));
            ops{end + 1} = op('Projections', 'ReflectInHyperPlane', {'reflectInHyperPlane'}, ...
                @(k, x) bl(A(k, x).reflectInHyperPlane(x.Normal)), ...
                @(p) mappedTruth(hyperplaneMap(p, dd(2.0)), p.Qa, p.Wa, rankTol));
            ops{end + 1} = op('Projections', 'ProjectOnHyperPlane', {'projectOnHyperPlane'}, ...
                @(k, x) bl(A(k, x).projectOnHyperPlane(x.Normal)), ...
                @(p) mappedTruth(hyperplaneMap(p, ONE), p.Qa, p.Wa, rankTol));

            % ---- Maps ------------------------------------------------------------------------
            ops{end + 1} = op('Maps', 'MapUsing', {'mapUsing'}, @(k, x) bl(A(k, x).mapUsing(x.Map)), ...
                @(p) mappedTruth(p.Map, p.Qa, p.Wa, rankTol, true));
            ops{end + 1} = op('Maps', 'RotateUsing (empty sequence)', {'rotateUsing'}, ...
                @(k, x) bl(A(k, x).rotateUsing([])), @(p) bt(kvA(p), absf(p.Wa)));
            ops{end + 1} = op('Maps', 'ZeroOutFirstRows', {'zeroOutFirstRows'}, ...
                @(k, x) bl(A(k, x).zeroOutFirstRows(x.Index)), ...
                @(p) mappedTruth(selector(p.N, p.Index, true), p.Qa, p.Wa, rankTol, true));
            ops{end + 1} = op('Maps', 'ZeroOutLastRows', {'zeroOutLastRows'}, ...
                @(k, x) bl(A(k, x).zeroOutLastRows(x.Index)), ...
                @(p) mappedTruth(selector(p.N, p.Index, false), p.Qa, p.Wa, rankTol, true));

            % ---- Coordinates -----------------------------------------------------------------
            ops{end + 1} = op('Coordinates', 'ToLocalCoordinates', {'toLocalCoordinates'}, ...
                @(k, x) vec(A(k, x).toLocalCoordinates(x.V)), @(p) ifGraded(p, @() MV(p.Qa.transpose() * p.V, p.V.Norm)));
            ops{end + 1} = op('Coordinates', 'ToWorldCoordinates', {'toWorldCoordinates'}, ...
                @(k, x) vec(A(k, x).toWorldCoordinates(x.Local)), @(p) ifGraded(p, @() MV(p.Qa * p.Local, p.Local.Norm)));
            ops{end + 1} = op('Coordinates', 'GetReciprocalBasis', {'getReciprocalBasis'}, ...
                @(k, x) mat(A(k, x).getReciprocalBasis()), @reciprocalBasisTruth);
            ops{end + 1} = op('Coordinates', 'GetMetricCrossMatrix', {'getMetricCrossMatrix'}, ...
                @(k, x) mat(A(k, x).getMetricCrossMatrix(x.X)), ...
                @(p) ifGraded(p, @() MV(p.Qa.transpose() * (p.M * p.X), p.Mu * p.X.Norm)));
            ops{end + 1} = op('Coordinates', 'GetMetricCrossVector', {'getMetricCrossVector'}, ...
                @(k, x) vec(A(k, x).getMetricCrossVector(x.V)), ...
                @(p) ifGraded(p, @() MV(p.Qa.transpose() * (p.M * p.V), p.Mu * p.V.Norm)));
            ops{end + 1} = op('Coordinates', 'GetCrossGramMatrix', {'getCrossGramMatrix'}, ...
                @(k, x) mat(A(k, x).getCrossGramMatrix(B(k, x))), ...
                @(p) ifGraded(p, @() MV(p.Qa.transpose() * (p.M * p.Qb), p.Mu * sqrt(gradeOf(p)))));

            % ---- Factorisation ---------------------------------------------------------------
            ops{end + 1} = op('Factorisation', 'FactorOut (factor of A)', {'factorOut'}, ...
                @(k, x) bl(A(k, x).factorOut(ev.factorInternal(k, x))), ...
                @(p) factored(nuga.validations.SubspacesAccuracyEvaluator.factorTruth(p.Qa, p.Wa, qFactor(p), ONE), ...
                absf(p.Wa)));
            ops{end + 1} = op('Factorisation', 'FactorOut (other blade)', {'factorOut'}, ...
                @(k, x) bl(A(k, x).factorOut(C(k, x))), @factorOtherTruth);
            ops{end + 1} = op('Factorisation', 'FactorOutVector', {'factorOutVector'}, ...
                @(k, x) bl(A(k, x).factorOutVector(x.InSpan)), @factorVectorTruth);
            ops{end + 1} = op('Factorisation', 'FactorOutVector (vector outside)', {'factorOutVector'}, ...
                @(k, x) bl(A(k, x).factorOutVector(x.V)), @factorOutsideTruth);
            ops{end + 1} = op('Factorisation', 'FactorOutProjectionOfVector', {'factorOutProjectionOfVector'}, ...
                @(k, x) bl(A(k, x).factorOutProjectionOfVector(x.V)), @factorProjectionTruth);
            ops{end + 1} = op('Factorisation', 'InverseProjectionOfVector', {'inverseProjectionOfVector'}, ...
                @(k, x) bl(A(k, x).inverseProjectionOfVector(x.V)), @inverseProjectionTruth);
            ops{end + 1} = op('Factorisation', 'Decompose (component in A)', {'decompose'}, ...
                @(k, x) vec(decomposePart(A(k, x), x.V, C(k, x), 1)), @(p) decomposeOracle(p, true));
            ops{end + 1} = op('Factorisation', 'Decompose (component in C)', {'decompose'}, ...
                @(k, x) vec(decomposePart(A(k, x), x.V, C(k, x), 2)), @(p) decomposeOracle(p, false));
            ops{end + 1} = op('Factorisation', 'SolveConstrainedLeastSquares', {'solveConstrainedLeastSquares'}, ...
                @(k, x) vec(A(k, x).solveConstrainedLeastSquares(x.Map, x.V)), @leastSquaresTruth);
            ops{end + 1} = op('Factorisation', 'SolveConstrainedTotalLeastSquares', ...
                {'solveConstrainedTotalLeastSquares'}, ...
                @(k, x) vec(A(k, x).solveConstrainedTotalLeastSquares(x.Map, x.V)), @totalLeastSquaresTruth);

            % ---- Interpolation ---------------------------------------------------------------
            ops{end + 1} = op('Interpolation', 'Slerp', {'slerp'}, @(k, x) bl(A(k, x).slerp(B(k, x), x.T)), ...
                @(p) slerpTruth(p, p.T));
            ops{end + 1} = op('Interpolation', 'GetKarcherMean (span)', {'getKarcherMean'}, ...
                @(k, x) ev.spanOf(A(k, x).getKarcherMean({A(k, x), B(k, x), ev.scaled(k, x, -2.0)}, 30)), @karcherTruth);
            ops{end + 1} = op('Interpolation', 'AlignWithBasis (aligned blade)', {'alignWithBasis'}, ...
                @(k, x) blu(alignPart(A(k, x), size(x.Qa, 2))), @(p) alignTruth(p, false));
            ops{end + 1} = op('Interpolation', 'AlignWithSubspace (aligned blade)', {'alignWithSubspace'}, ...
                @(k, x) blu(alignPart(A(k, x), B(k, x))), @(p) alignTruth(p, true));
            ops{end + 1} = op('Interpolation', 'AlignWithBasis (consistency with the similitude)', {'alignWithBasis'}, ...
                @(k, x) alignmentConsistency(ev, A(k, x), size(x.Qa, 2), x), @consistencyTruth);
            ops{end + 1} = op('Interpolation', 'AlignWithSubspace (consistency with the similitude)', ...
                {'alignWithSubspace'}, @(k, x) alignmentConsistency(ev, A(k, x), B(k, x), x), @consistencyTruth);

            % ---- Arithmetic ------------------------------------------------------------------
            ops{end + 1} = op('Arithmetic', 'operator + (unary)', {'uplus'}, @(k, x) bl(+A(k, x)), ...
                @(p) scaledTruth(p, ONE));
            ops{end + 1} = op('Arithmetic', 'operator − (unary)', {'uminus'}, @(k, x) bl(-A(k, x)), ...
                @(p) scaledTruth(p, -ONE));
            ops{end + 1} = op('Arithmetic', 'Negative', {'negative'}, @(k, x) bl(A(k, x).negative()), ...
                @(p) scaledTruth(p, -ONE));
            ops{end + 1} = op('Arithmetic', 'operator * (scalar, blade)', {'mtimes'}, @(k, x) bl(x.S * A(k, x)), ...
                @(p) scaledTruth(p, p.S));
            ops{end + 1} = op('Arithmetic', 'operator * (blade, scalar)', {'mtimes'}, @(k, x) bl(A(k, x) * x.S), ...
                @(p) scaledTruth(p, p.S));
            ops{end + 1} = op('Arithmetic', 'operator /', {'mrdivide'}, @(k, x) bl(A(k, x) / x.S), ...
                @(p) scaledTruth(p, ONE / p.S));
            ops{end + 1} = op('Arithmetic', 'Times', {'times'}, @(k, x) bl(A(k, x).times(x.S)), ...
                @(p) scaledTruth(p, p.S));
            ops{end + 1} = op('Arithmetic', 'Divide', {'divide'}, @(k, x) bl(A(k, x).divide(x.S)), ...
                @(p) scaledTruth(p, ONE / p.S));
            ops{end + 1} = op('Arithmetic', 'WithScaledWeight', {'withScaledWeight'}, ...
                @(k, x) bl(A(k, x).withScaledWeight(x.S)), @(p) scaledTruth(p, p.S));
            ops{end + 1} = op('Arithmetic', 'WithWeight', {'withWeight'}, @(k, x) bl(A(k, x).withWeight(x.S)), ...
                @(p) bt(nuga.validations.KVector.of(p.Qa, p.S), absf(p.S)));
            ops{end + 1} = op('Arithmetic', 'WithWeight (NaN)', {'withWeight'}, @(k, x) bl(A(k, x).withWeight(NaN)), ...
                @(p) UV('non-finite weight'));
            ops{end + 1} = op('Arithmetic', 'DivideByMagnitude', {'divideByMagnitude'}, ...
                @(k, x) bl(A(k, x).divideByMagnitude()), @(p) ifRegular(p, @() scaledTruth(p, ONE / sqrt(abs(magSq(p))))));
            ops{end + 1} = op('Arithmetic', 'DivideByMagnitudeSquared', {'divideByMagnitudeSquared'}, ...
                @(k, x) bl(A(k, x).divideByMagnitudeSquared()), @(p) ifRegular(p, @() scaledTruth(p, ONE / magSq(p))));
            ops{end + 1} = op('Arithmetic', 'AddSubspace (other blade)', {'addSubspace'}, ...
                @(k, x) bl(A(k, x).addSubspace(B(k, x))), @(p) otherSum(p, 1));
            ops{end + 1} = op('Arithmetic', 'operator + (blades)', {'plus'}, @(k, x) bl(A(k, x) + B(k, x)), ...
                @(p) otherSum(p, 1));
            ops{end + 1} = op('Arithmetic', 'SubtractSubspace (other blade)', {'subtractSubspace'}, ...
                @(k, x) bl(A(k, x).subtractSubspace(B(k, x))), @(p) otherSum(p, -1));
            ops{end + 1} = op('Arithmetic', 'operator − (blades)', {'minus'}, @(k, x) bl(A(k, x) - B(k, x)), ...
                @(p) otherSum(p, -1));
            ops{end + 1} = op('Arithmetic', 'AddSubspace (parallel blade)', {'addSubspace'}, ...
                @(k, x) bl(A(k, x).addSubspace(ev.scaled(k, x, 3.0))), @(p) sumTruth(p, kvA(p).scale(dd(3.0)), true, 1));
            ops{end + 1} = op('Arithmetic', 'SubtractSubspace (parallel blade)', {'subtractSubspace'}, ...
                @(k, x) bl(A(k, x).subtractSubspace(ev.scaled(k, x, 3.0))), ...
                @(p) sumTruth(p, kvA(p).scale(dd(3.0)), true, -1));
            ops{end + 1} = op('Arithmetic', 'AddScalarSubspace', {'addScalarSubspace'}, ...
                @(k, x) bl(A(k, x).addScalarSubspace(x.S)), @(p) scalarSum(p, p.Wa + p.S));
            ops{end + 1} = op('Arithmetic', 'operator + (blade, scalar)', {'plus'}, @(k, x) bl(A(k, x) + x.S), ...
                @(p) scalarSum(p, p.Wa + p.S));
            ops{end + 1} = op('Arithmetic', 'operator + (scalar, blade)', {'plus'}, @(k, x) bl(x.S + A(k, x)), ...
                @(p) scalarSum(p, p.Wa + p.S));
            ops{end + 1} = op('Arithmetic', 'SubtractScalarSubspace', {'subtractScalarSubspace'}, ...
                @(k, x) bl(A(k, x).subtractScalarSubspace(x.S)), @(p) scalarSum(p, p.Wa - p.S));
            ops{end + 1} = op('Arithmetic', 'operator − (blade, scalar)', {'minus'}, @(k, x) bl(A(k, x) - x.S), ...
                @(p) scalarSum(p, p.Wa - p.S));
            ops{end + 1} = op('Arithmetic', 'operator − (scalar, blade)', {'minus'}, @(k, x) bl(x.S - A(k, x)), ...
                @(p) scalarSum(p, p.S - p.Wa));
            ops{end + 1} = op('Arithmetic', 'AddScalarSubspace (NaN)', {'addScalarSubspace'}, ...
                @(k, x) bl(A(k, x).addScalarSubspace(NaN)), @(p) UV('non-finite scalar'));
            ops{end + 1} = op('Arithmetic', 'AddVectorSubspace', {'addVectorSubspace'}, ...
                @(k, x) bl(A(k, x).addVectorSubspace(x.V)), @(p) vectorSum(p, 1, 1));
            ops{end + 1} = op('Arithmetic', 'operator + (blade, vector)', {'plus'}, @(k, x) bl(A(k, x) + x.V), ...
                @(p) vectorSum(p, 1, 1));
            ops{end + 1} = op('Arithmetic', 'operator + (vector, blade)', {'plus'}, ...
                @(k, x) bl(nuga.validations.SubspacesAccuracyEvaluator.raddVector(x.V, A(k, x))), @(p) vectorSum(p, 1, 1));
            ops{end + 1} = op('Arithmetic', 'SubtractVectorSubspace', {'subtractVectorSubspace'}, ...
                @(k, x) bl(A(k, x).subtractVectorSubspace(x.V)), @(p) vectorSum(p, 1, -1));
            ops{end + 1} = op('Arithmetic', 'operator − (blade, vector)', {'minus'}, @(k, x) bl(A(k, x) - x.V), ...
                @(p) vectorSum(p, 1, -1));
            ops{end + 1} = op('Arithmetic', 'operator − (vector, blade)', {'minus'}, ...
                @(k, x) bl(nuga.validations.SubspacesAccuracyEvaluator.rsubVector(x.V, A(k, x))), @(p) vectorSum(p, -1, 1));
            catalog = ops;
        end
    end

    % ================================================================ generation and invocation statics
    methods (Static, Hidden)
        function s = wideScale(random, maxExponent)
            %WIDESCALE 10^(-6 + (maxExponent + 6)*u) (Python _wide_scale).
            s = 10.0 ^ (-6.0 + (maxExponent + 6.0) * random.nextDouble());
        end

        function w = signedWeight(random)
            %SIGNEDWEIGHT +-(0.5 + 1.5u), sign drawn first (Python _signed_weight).
            if random.next(2) == 0
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            w = sgn * (0.5 + 1.5 * random.nextDouble());
        end

        function r = normRatio(frame, v)
            %NORMRATIO <v, v>_M / |v|^2 as a double (0 for v = 0) (Python _norm_ratio).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            ee = v.transpose() * v;
            e = ee.A(1, 1);
            if logical(e == 0)
                r = 0.0;
            else
                r = nuga.validations.DD.toDouble(nuga.validations.OracleCommon.normSq(frame.Metric, v) / e);
            end
        end

        function out = randomCoefficients(random, rows, columns)
            %RANDOMCOEFFICIENTS rows x columns DDMatrix of 2u - 1 draws, column by column (Python _random_coefficients).
            values = zeros(rows, columns);
            for j = 1:columns
                for i = 1:rows
                    values(i, j) = 2.0 * random.nextDouble() - 1.0;
                end
            end
            out = nuga.validations.DDMatrix.fromReal(values);
        end

        function s = sub(k, q, w)
            %SUB The contestant's subspace of basis q and weight w (the scalar w for q with no column) (Python _sub).
            if size(q, 2) == 0
                s = k.Space.scalar(w);
            else
                s = k.Space.subspace(q, w, true);
            end
        end

        function data = raw(s)
            %RAW [grade; weight; basis (column-major)] of a subspace (Python _raw).
            data = [double(s.SubspaceDimensions); double(s.Weight)];
            if s.SubspaceDimensions > 0
                b = double(s.getBasisMatrix());
                data = [data; b(:)];
            end
        end

        function data = rawTruth(q, w)
            %RAWTRUTH [grade; weight; basis (column-major)] of a DD basis q and a double weight w (Python _raw_truth).
            data = [double(q.Columns); double(w)];
            if q.Columns > 0
                data = [data; q.toColumnMajorArray()];
            end
        end

        function v = determinantValue(data)
            %DETERMINANTVALUE ScalarValue sign*exp(logAbs) of a [sign, logAbs(, value)] determinant (Python _determinant_value).
            sgn = data(1);
            logAbs = data(2);
            if sgn == 0
                value = 0.0;
            elseif sgn > 0
                value = exp(logAbs);
            else
                value = -exp(logAbs);
            end
            v = nuga.validations.ScalarValue(nuga.validations.DD.dd(value));
        end

        function r = raddVector(v, blade)
            %RADDVECTOR v + blade (C# operator): the reflected addition of the subspace (Python _radd_vector).
            r = v + blade;
        end

        function r = rsubVector(v, blade)
            %RSUBVECTOR v - blade: the reflected subtraction of the subspace (Python _rsub_vector).
            r = v - blade;
        end

        function [masks, index] = layout(n, k)
            %LAYOUT Masks of the k-subsets of {1..n} and index(mask + 1) = 1-based position (Python _layout, cached).
            persistent cache
            if isempty(cache)
                cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
            end
            key = sprintf('%d,%d', n, k);
            if isKey(cache, key)
                entry = cache(key);
            else
                masks = nuga.validations.OracleKernels.subsets(n, k);
                index = zeros(1, 2 ^ n);
                index(masks + 1) = 1:numel(masks);
                entry = struct('Masks', masks, 'Index', index);
                cache(key) = entry;
            end
            masks = entry.Masks;
            index = entry.Index;
        end
    end

    % ================================================================ module functions
    methods (Static)
        function y = ddOf(x)
            %DDOF A DD scalar of a number (converted exactly) or the DD value itself (Python dd_).
            if isa(x, 'sym')
                y = x;
            else
                y = nuga.validations.DD.dd(double(x));
            end
        end

        function kind = imageRank(columns, rankTolerance)
            %IMAGERANK FULL, EXACT_LOSS or UNDECIDED: the rank of the columns by Gram-Schmidt with re-orthogonalisation.
            %   EXACT_LOSS when a column keeps at most 1e-24 of its norm; UNDECIDED when a remaining
            %   norm is not above 100 * max(rankTolerance * largest, rankTolerance).
            k = columns.Columns;
            if k == 0
                kind = nuga.validations.SubspacesAccuracyEvaluator.FULL;
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = columns.Rows;
            diagonal = zeros(1, k);
            largest = 0.0;
            qm = [];
            for j = 1:k
                v = columns.A(:, j);
                original = pmax(nuga.validations.DD.toDouble(nuga.validations.DDMatrix.froOf(v, n, 1)), 1e-300);
                if j > 1
                    for pass = 1:2
                        v = v - qm * (qm.' * v);
                    end
                end
                nrm = nuga.validations.DDMatrix.froOf(v, n, 1);
                d = nuga.validations.DD.toDouble(nrm);
                diagonal(j) = d;
                largest = pmax(largest, d);
                if d <= 1e-24 * original
                    kind = nuga.validations.SubspacesAccuracyEvaluator.EXACT_LOSS;
                    return;
                end
                qm = [qm, v / nrm]; %#ok<AGROW>
            end
            if k == 1
                if diagonal(1) > 0.0
                    kind = nuga.validations.SubspacesAccuracyEvaluator.FULL;
                else
                    kind = nuga.validations.SubspacesAccuracyEvaluator.EXACT_LOSS;
                end
                return;
            end
            threshold = pmax(rankTolerance * largest, rankTolerance);
            if all(diagonal > 100.0 * threshold)
                kind = nuga.validations.SubspacesAccuracyEvaluator.FULL;
            else
                kind = nuga.validations.SubspacesAccuracyEvaluator.UNDECIDED;
            end
        end

        function s = reverseSign(grade)
            %REVERSESIGN (-1)^(grade*(grade-1)/2), the sign of the reverse of a blade of the grade.
            if mod(floor(grade * (grade - 1) / 2), 2) == 0
                s = 1;
            else
                s = -1;
            end
        end

        function r = leftContraction(metric, q, weight, x)
            %LEFTCONTRACTION (weight * q_1 ^ ... ^ q_j) ⌋ X for the k-vector X (zero scalar when j > grade X).
            if q.Columns > x.Grade
                r = nuga.validations.KVector.scalar(x.Dimensions, nuga.validations.DD.ZERO);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            r = x;
            for j = q.Columns:-1:1
                r = r.contract(metric * q.column(j));
            end
            r = r.scale(weight);
        end

        function r = rightContraction(metric, qa, wa, qb, wb)
            %RIGHTCONTRACTION A ⌊ B for the blades (qa, wa) and (qb, wb), through the reverse and the left contraction.
            rr = qa.Columns;
            s = qb.Columns;
            n = metric.Rows;
            if s > rr
                r = nuga.validations.KVector.scalar(n, nuga.validations.DD.ZERO);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            rsg = @nuga.validations.SubspacesAccuracyEvaluator.reverseSign;
            reversedA = nuga.validations.KVector.of(qa, wa).scale(rsg(rr));
            inner = nuga.validations.SubspacesAccuracyEvaluator.leftContraction(metric, qb, ...
                nuga.validations.SubspacesAccuracyEvaluator.ddOf(wb) * rsg(s), reversedA);
            r = inner.scale(rsg(rr - s));
        end

        function y = ddExp(x)
            %DDEXP exp(x) of a DD value (Python dd_exp).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            y = exp(x);
        end

        function y = ddLog(x)
            %DDLOG log(x) of a DD value (complex for x < 0, as ctx.log) (Python dd_log).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            y = log(x);
        end

        function [c, s] = cosSin(x)
            %COSSIN [cos(x), sin(x)] of a DD value (Python cos_sin).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            c = cos(x);
            s = sin(x);
        end

        function t = ddAtan2(y, x)
            %DDATAN2 atan2(y, x) in DD; 0 or pi for y == 0 (by the sign of x) (Python module atan2).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if logical(y == 0)
                if nuga.validations.DD.toDouble(x) >= 0.0
                    t = nuga.validations.DD.ZERO;
                else
                    t = nuga.validations.DD.PI;
                end
                return;
            end
            t = atan2(y, x);
        end

        function [su, sigma, sv] = jacobiSvd(d)
            %JACOBISVD Thin SVD D = U*diag(sigma)*V' in DD, sigma descending (sym column) (Python jacobi_svd).
            %   U is m x k, V is k x k for an m x k DDMatrix D. Computed by the symbolic engine's svd
            %   (see the class help); for m < k the trailing singular values are 0 and the trailing
            %   columns of U are zero.
            m = d.Rows;
            k = d.Columns;
            if k == 0
                su = nuga.validations.DDMatrix(m, 0);
                sigma = sym(zeros(0, 1));
                sv = nuga.validations.DDMatrix(0, 0);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if m >= k
                [u, s, v] = svd(d.A, 'econ');
                sigma = nuga.validations.SubspacesAccuracyEvaluator.diagonalOf(s, k);
            else
                [u, s, v] = svd(d.A);
                sigma = [nuga.validations.SubspacesAccuracyEvaluator.diagonalOf(s, m); sym(zeros(k - m, 1))];
                u = [u, sym(zeros(m, k - m))];
            end
            su = nuga.validations.DDMatrix.wrap(u, m, k);
            sv = nuga.validations.DDMatrix.wrap(v, k, k);
        end

        function sigma = jacobiSingularValues(d)
            %JACOBISINGULARVALUES The singular values of jacobiSvd(d) alone (where Python discards U and V).
            m = d.Rows;
            k = d.Columns;
            if k == 0
                sigma = sym(zeros(0, 1));
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            s = svd(d.A);
            if m < k
                sigma = [s(:); sym(zeros(k - m, 1))];
            else
                sigma = s(:);
            end
        end

        function angles = principalAngles(qa, qb)
            %PRINCIPALANGLES Principal angles atan2(sin, cos) of the orthonormal bases qa, qb (sym column, ascending).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            cosines = nuga.validations.SubspacesAccuracyEvaluator.jacobiSingularValues(qa.transpose() * qb);
            rejected = qb - qa * (qa.transpose() * qb);
            sines = nuga.validations.SubspacesAccuracyEvaluator.jacobiSingularValues(rejected);
            k = numel(cosines);
            angles = sym(zeros(k, 1));
            for i = 1:k
                angles(i) = nuga.validations.SubspacesAccuracyEvaluator.ddAtan2(sines(k + 1 - i), cosines(i));
            end
        end

        function e = gramEigenvalues(metric, q)
            %GRAMEIGENVALUES Ascending eigenvalues (doubles) of the rounded Gram matrix q'*M*q.
            if q.Columns == 0
                e = zeros(0, 1);
                return;
            end
            gm = toReal(q.transpose() * (metric * q));
            e = sort(eig((gm + gm.') / 2));
        end

        function [rank, ambiguous, smallest, tau] = gramRank(p, q)
            %GRAMRANK Rank of the Gram matrix of q at tau = Rank * max(mu, largest |eigenvalue|), and whether it is ambiguous.
            ev = nuga.validations.SubspacesAccuracyEvaluator.gramEigenvalues(p.M, q);
            if isempty(ev)
                rank = 0;
                ambiguous = false;
                smallest = Inf;
                tau = 0.0;
                return;
            end
            a = abs(ev);
            largest = max(a);
            tau = p.Tol.Rank * pmax(p.Mu, largest);
            smallest = min(a);
            rank = sum(a > tau);
            ambiguous = any(a >= 1e-2 * tau & a <= 1e2 * tau);
        end

        function pr = projector(p, q)
            %PROJECTOR The M-orthogonal projector q*(q'*M*q)^-1*q'*M onto span(q); [] when the Gram matrix is (near) singular.
            n = p.N;
            if q.Columns == 0
                pr = nuga.validations.DDMatrix(n, n);
                return;
            end
            if q.Columns == n
                pr = nuga.validations.DDMatrix.identity(n);
                return;
            end
            [rank, ambiguous] = nuga.validations.SubspacesAccuracyEvaluator.gramRank(p, q);
            if rank < q.Columns || ambiguous
                pr = [];
                return;
            end
            gram = q.transpose() * (p.M * q);
            pr = q * gram.solve(q.transpose() * p.M);
        end

        function d = gramDeterminant(p, q)
            %GRAMDETERMINANT det(q'*M*q) in DD (1 for no column).
            if q.Columns == 0
                d = nuga.validations.DD.ONE;
                return;
            end
            gram = q.transpose() * (p.M * q);
            d = nuga.validations.SubspacesAccuracyEvaluator.determinantOf(gram);
        end

        function r = factorTruth(qa, wa, qc, wc)
            %FACTORTRUTH The k-vector X with X ^ (wc*qc) = A (A = wa*qa) closest to A, or [] (Python factor_truth).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            k = qa.Columns;
            j = qc.Columns;
            r = [];
            if j > k
                return;
            end
            ddOf = @nuga.validations.SubspacesAccuracyEvaluator.ddOf;
            if j == 0
                r = nuga.validations.KVector.of(qa, ddOf(wa) / ddOf(wc));
                return;
            end
            qcOrthonormal = qc.orthonormalize();
            if qcOrthonormal.Columns ~= j
                return;
            end
            rest = qa - qcOrthonormal * (qcOrthonormal.transpose() * qa);
            [u, sigma] = nuga.validations.SubspacesAccuracyEvaluator.jacobiSvd(rest);
            basis = u.subColumns(1, k - j);
            sd = double(sigma);
            for i = 1:k - j
                if ~(sd(i) > 1e-8)
                    return;
                end
            end
            product = nuga.validations.KVector.of(basis.append(qc), wc);
            a = nuga.validations.KVector.of(qa, wa);
            ac = a.Coefficients;
            pc = product.Coefficients;
            count = min(a.Count, product.Count);
            if a.Count ~= product.Count
                ac = ac(1:count);
                pc = pc(1:count);
            end
            dotValue = feval(symengine, '_mult', feval(symengine, 'transpose', ac), pc);
            normSq = feval(symengine, '_mult', feval(symengine, 'transpose', pc), pc);
            dotValue = dotValue(1);     % scalars: a 1 x 1 product is a MuPAD matrix
            normSq = normSq(1);
            if logical(normSq == 0)
                % The product is zero when every minor is numerically singular: outside the reach of
                % the oracle, so there is no truth value ([]).
                return;
            end
            r = nuga.validations.KVector.of(basis, dotValue / normSq);
        end

        function v = zeroBladeTruth(scale)
            %ZEROBLADETRUTH A truth scored by |Plucker coordinates| / scale of the actual blade (the zero blade).
            v = nuga.validations.ResidualValue(@(actual) ...
                nuga.validations.SubspacesAccuracyEvaluator.zeroBladeResidual(actual, scale), 'zero blade');
        end

        function v = bladeTruth(x, scale, unoriented)
            %BLADETRUTH BladeValue of the k-vector x, or the zero-blade truth when |x| <= 1e-20 * scale.
            if nargin < 3
                unoriented = false;
            end
            if ~(x.Norm > 1e-20 * pmax(scale, 1e-300))
                v = nuga.validations.SubspacesAccuracyEvaluator.zeroBladeTruth(scale);
                return;
            end
            v = nuga.validations.BladeValue(x.Dimensions, x.Grade, x.Coefficients, unoriented);
        end

        function v = decide(value, varargin)
            %DECIDE DecisionValue of value with the decisive (quantity, threshold) part: decide(value, [q1, t1], ...).
            %   The decisive part has the smallest |log(q / t)|; the decision is ambiguous when
            %   1e-2 <= q / t <= 1e2. Without parts: quantity +Inf, threshold 0.
            if isempty(varargin)
                v = nuga.validations.DecisionValue(value, Inf, 0.0);
                return;
            end
            best = 0;
            bestKey = Inf;
            for i = 1:numel(varargin)
                t = varargin{i};
                key = abs(log(pmax(t(1), 1e-300) / pmax(t(2), 1e-300)));
                if best == 0 || key < bestKey
                    best = i;
                    bestKey = key;
                end
            end
            decisive = varargin{best};
            ratio = decisive(1) / pmax(decisive(2), 1e-300);
            v = nuga.validations.DecisionValue(value, decisive(1), decisive(2), 1e-2 <= ratio && ratio <= 1e2);
        end

        function r = contractOntoPseudoscalar(metric, q, w)
            %CONTRACTONTOPSEUDOSCALAR (w * q_1 ^ ... ^ q_k) ⌋ I for the unit pseudoscalar I.
            r = nuga.validations.SubspacesAccuracyEvaluator.leftContraction(metric, q, w, ...
                nuga.validations.KVector.of(nuga.validations.DDMatrix.identity(metric.Rows), nuga.validations.DD.ONE));
        end

        function r = hodgeDual(q, w)
            %HODGEDUAL The Euclidean Hodge dual of w * q_1 ^ ... ^ q_k as a k-vector.
            r = nuga.validations.SubspacesAccuracyEvaluator.contractOntoPseudoscalar( ...
                nuga.validations.DDMatrix.identity(q.Rows), q, w).scale( ...
                nuga.validations.SubspacesAccuracyEvaluator.reverseSign(q.Columns));
        end

        function q = joinBasis(q1, q2)
            %JOINBASIS Orthonormal basis of span(q1) + span(q2) from the SVD; [] when the rank is ambiguous.
            all = q1.append(q2);
            if all.Columns == 0
                q = all;
                return;
            end
            [u, sigma] = nuga.validations.SubspacesAccuracyEvaluator.jacobiSvd(all);
            sd = double(sigma);
            largest = sd(1);
            if ~(largest > 0.0)
                q = nuga.validations.DDMatrix(q1.Rows, 0);
                return;
            end
            rank = 0;
            for i = 1:numel(sd)
                ratio = sd(i) / largest;
                if 1e-14 <= ratio && ratio <= 1e-7
                    q = [];
                    return;
                end
                if ratio > 1e-10
                    rank = rank + 1;
                end
            end
            q = u.subColumns(1, rank);
        end

        function q = meetBasis(qa, qb)
            %MEETBASIS Orthonormal basis of span(qa) ∩ span(qb) (cosines within 1e-12 of 1); [] when ambiguous.
            if qa.Columns == 0 || qb.Columns == 0
                q = nuga.validations.DDMatrix(qa.Rows, 0);
                return;
            end
            [u, sigma] = nuga.validations.SubspacesAccuracyEvaluator.jacobiSvd(qa.transpose() * qb);
            sd = double(sigma);
            count = 0;
            for i = 1:numel(sd)
                gap = 1.0 - sd(i);
                if 1e-12 < gap && gap <= 1e-4
                    q = [];
                    return;
                end
                if gap <= 1e-12
                    count = count + 1;
                end
            end
            qu = qa * u;
            q = qu.subColumns(1, count);
        end

        function q = karcherSpan(subspaces)
            %KARCHERSPAN Karcher mean of the spans (a cell of orthonormal bases) by Grassmann log/exp steps; [] on failure.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            svdOf = @nuga.validations.SubspacesAccuracyEvaluator.jacobiSvd;
            q = subspaces{1};
            k = q.Columns;
            n = q.Rows;
            count = numel(subspaces);
            for iteration = 1:300
                delta = nuga.validations.DDMatrix(n, k);
                for i = 1:count
                    s = subspaces{i};
                    cross = q.transpose() * s;
                    d = s * cross.inverse() - q;
                    [u, sigma, v] = svdOf(d);
                    at = atan(sigma);   % ddAtan2(sigma, 1) for sigma >= 0 (0 for sigma == 0)
                    ua = nuga.validations.DDMatrix.wrap(u.A .* at.', n, k);
                    delta = delta + ua * v.transpose();
                end
                delta = delta.scale(nuga.validations.DD.ONE / nuga.validations.DD.dd(count));
                step = delta.Norm;
                [u, sigma, v] = svdOf(delta);
                qv = q * v;
                moved = nuga.validations.DDMatrix.wrap(qv.A .* cos(sigma).' + u.A .* sin(sigma).', n, k);
                q = orthonormalize(moved * v.transpose());
                if q.Columns ~= k
                    q = [];
                    return;
                end
                if step < 1e-30
                    break;
                end
            end
        end
    end

    methods (Static, Hidden)
        function d = determinantOf(m)
            %DETERMINANTOF m.determinant() with Python's (mpmath's) rule: 0 when mpmath's pivoted LU declares m singular.
            %   Python's DDMatrix.determinant is mpmath's det, which returns 0 when LU_decomp meets a
            %   pivot or row sum <= ||m||_1 * 2^-105 (KVector.numericallySingular, decided on the
            %   rounded matrix); DDMatrix.determinant returns the vpa determinant (about 1e-33 for
            %   the Gram matrix of a null blade of grade >= 2).
            if m.Rows > 1 && nuga.validations.KVector.numericallySingular(m.toReal())
                d = nuga.validations.DD.ZERO;
            else
                d = m.determinant();
            end
        end

        function s = zeroBladeResidual(actual, scale)
            %ZEROBLADERESIDUAL |Plucker coordinates| / max(scale, 1e-300) of a BladeValue (the zero-blade residual).
            if isa(actual, 'nuga.validations.BladeValue')
                d = double(actual.Plucker);
                total = 0.0;
                for i = 1:numel(d)
                    total = total + d(i) ^ 2;
                end
                s = nuga.validations.Score(sqrt(total) / pmax(scale, 1e-300));
                return;
            end
            s = nuga.validations.Score(Inf, sprintf('unexpected output type %s', nuga.validations.Harness.shortName(actual)));
        end

        function d = diagonalOf(s, r)
            %DIAGONALOF The first r diagonal entries of the sym matrix s as a column (diag of a row builds a matrix).
            if r == 1
                d = s(1, 1);
                return;
            end
            d = s(sub2ind(size(s), 1:r, 1:r));
            d = d(:);
        end
    end
end

% =================================================================== local helpers (catalog)
% Names must not shadow operator functions or builtins (le, lt, plus, null, factor, ...):
% local functions take precedence inside this file.

function m = pmax(a, b)
% Python max(a, b): b when b > a, otherwise a (NaN in a is kept, as in Python).
if b > a
    m = b;
else
    m = a;
end
end

function o = op(group, name, covers, invoke, oracle, kind)
    %OP One entry of the operation catalog.
if nargin < 6
    kind = nuga.validations.OperationKind.VALUE;
end
o = nuga.validations.Operation(name, group, covers, invoke, oracle, kind);
end

function d = hiOf(x)
    %HIOF Leading double of a double-double number.
d = nuga.validations.DD.hi(x);
end

function x = absf(w)
    %ABSF Absolute value as a double.
x = abs(nuga.validations.DD.toDouble(w));
end

function s = parity(k)
% +1 for even k, -1 for odd k.
if mod(k, 2) == 0
    s = 1;
else
    s = -1;
end
end

function d = detOf(m)
    %DETOF Determinant of a double-double matrix.
d = nuga.validations.SubspacesAccuracyEvaluator.determinantOf(m);
end

function k = gradeOf(p)
    %GRADEOF Grade of the blade A.
k = p.Qa.Columns;
end

function x = kvA(p)
    %KVA Reference k-vector of the blade A (cached).
x = p.cached('ka', @() nuga.validations.KVector.of(p.Qa, p.Wa));
end

function x = kvB(p)
    %KVB Reference k-vector of the blade B (cached).
x = p.cached('kb', @() nuga.validations.KVector.of(p.Qb, p.Wb));
end

function x = kvC(p)
    %KVC Reference k-vector of the blade C (cached).
x = p.cached('kc', @() nuga.validations.KVector.of(p.Qc, p.Wc));
end

function q = qFactor(p)
    %QFACTOR Basis of a factor of A: all columns but the last.
q = p.Qa.subColumns(1, max(p.Qa.Columns - 1, 0));
end

function q = qReversed(p)
    %QREVERSED Basis of the reverse of A: the first column changes sign.
q = p.Qa;
if q.Columns > 0
    q.A(:, 1) = -q.A(:, 1);
end
end

function w = wReversed(p)
    %WREVERSED Weight that goes with qReversed.
if p.Qa.Columns == 0
    w = -p.Wa;
else
    w = p.Wa;
end
end

function s = gramRankA(p)
    %GRAMRANKA Rank data of the Gram matrix of A (cached).
s = p.cached('gram_rank_a', @() gramRankStruct(p, p.Qa));
end

function s = gramRankStruct(p, q)
    %GRAMRANKSTRUCT Rank data of a Gram matrix as a struct (Rank, Ambiguous, Smallest, Tau).
[rank, ambiguous, smallest, tau] = nuga.validations.SubspacesAccuracyEvaluator.gramRank(p, q);
s = struct('Rank', rank, 'Ambiguous', ambiguous, 'Smallest', smallest, 'Tau', tau);
end

function tf = degenerate(p, q)
% Python degenerate(p, q) for q other than A.
if q.Columns == 0
    tf = false;
    return;
end
s = gramRankStruct(p, q);
tf = s.Rank < q.Columns || s.Ambiguous;
end

function tf = degenerateA(p)
% degenerate(p, p.qa), with the Gram rank of A cached.
if p.Qa.Columns == 0
    tf = false;
    return;
end
s = gramRankA(p);
tf = s.Rank < p.Qa.Columns || s.Ambiguous;
end

function d = gramDetA(p)
    %GRAMDETA Determinant of the Gram matrix of A (cached).
d = p.cached('gram_det_a', @() nuga.validations.SubspacesAccuracyEvaluator.gramDeterminant(p, p.Qa));
end

function x = magSq(p)
    %MAGSQ Squared magnitude of A: weight^2 times the Gram determinant.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
x = p.Wa * p.Wa * gramDetA(p);
end

function s = gramScale(p, k)
    %GRAMSCALE Size of a k x k Gram determinant for the metric scale Mu; the unit of its errors.
s = p.Mu ^ k;
end

function v = ifGraded(p, f)
% f() unless A is a scalar (None).
if gradeOf(p) == 0
    v = [];
else
    v = f();
end
end

function v = ifRegular(p, f)
% f() unless the Gram matrix of A is degenerate (None).
if degenerateA(p)
    v = [];
else
    v = f();
end
end

function pr = projectorA(p)
    %PROJECTORA Metric projector on A, [] when A is null (cached).
pr = p.cached('projector_a', @() nuga.validations.SubspacesAccuracyEvaluator.projector(p, p.Qa));
end

function pr = projectorB(p)
    %PROJECTORB Metric projector on B, [] when B is null (cached).
pr = p.cached('projector_b', @() nuga.validations.SubspacesAccuracyEvaluator.projector(p, p.Qb));
end

% ---- Data ------------------------------------------------------------------------------------

function v = shapeInvoke(a)
    %SHAPEINVOKE Library value of Shape and counts.
v = nuga.validations.OracleCommon.flags(a.SpaceDimensions, a.SubspaceDimensions, a.DualSubspaceDimensions, a.Grade, ...
    a.SubspaceDimensions, a.BaseSpace.Dimensions, a.BaseGrassmannSpace.Dimensions);
end

function v = tolInvoke(a)
    %TOLINVOKE Library value of Tolerances.
t = a.Tolerances;
v = nuga.validations.OracleCommon.flags(t.Zero, t.Geometric, t.Equivalence, t.Rank);
end

function v = weightsInvoke(a)
    %WEIGHTSINVOKE Library value of Weights.
v = nuga.validations.OracleCommon.flags(a.Weight, a.AbsWeight, a.BaseGrassmannSubspace.Weight);
end

function v = gradeFlagsInvoke(a, x)
    %GRADEFLAGSINVOKE Library value of Grade and weight flags.
v = nuga.validations.OracleCommon.flags(a.isScalar(), a.isVector(), a.isBivector(), a.isTrivector(), ...
    a.isOfGrade(x.Index), a.isZero(), a.isNearZero(), a.isNearZero(1e-9), a.isNearUnitWeight());
end

function v = gradeFlagsTruth(p)
    %GRADEFLAGSTRUTH Reference value of Grade and weight flags.
w = abs(hiOf(p.Wa));
k = gradeOf(p);
v = nuga.validations.OracleCommon.flags(k == 0, k == 1, k == 2, k == 3, k == p.Index, w == 0.0, w <= p.Tol.Zero, ...
    w <= 1e-9, abs(w - 1.0) <= p.Tol.Equivalence);
end

function v = weightedGramTruth(p)
    %WEIGHTEDGRAMTRUTH Reference value of WeightedMetricGramMatrix.
k = gradeOf(p);
if k == 0
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
gram = p.Qa.transpose() * (p.M * p.Qa);
c2 = nuga.validations.SubspacesAccuracyEvaluator.ddExp(nuga.validations.SubspacesAccuracyEvaluator.ddLog(abs(p.Wa)) ...
    * nuga.validations.DD.dd(2.0 / k));
weighted = gram.scale(c2);
if hiOf(p.Wa) < 0.0
    w = weighted.A;
    for i = 1:k
        w(k, i) = -w(k, i);
        w(i, k) = -w(i, k);
    end
    weighted = nuga.validations.DDMatrix.wrap(w, k, k);
end
v = nuga.validations.MatrixValue(weighted);
end

function v = gramRankTruth(p)
    %GRAMRANKTRUTH Reference value of MetricGramRank.
s = gramRankA(p);
if s.Ambiguous
    v = [];
else
    v = nuga.validations.OracleCommon.flags(s.Rank);
end
end

function v = nullDecision(p, q)
    %NULLDECISION Expected decision of IsNull, IsNull (null blade).
if q.Columns == 0
    v = nuga.validations.DecisionValue(false, Inf, 0.0);
    return;
end
s = gramRankStruct(p, q);
v = nuga.validations.SubspacesAccuracyEvaluator.decide(s.Rank < q.Columns, [s.Smallest, s.Tau]);
end

function v = metricVolumeTruth(p)
    %METRICVOLUMETRUTH Reference value of MetricVolume.
if degenerateA(p)
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
v = nuga.validations.ScalarValue(sqrt(abs(gramDetA(p))));
end

% ---- Index-defined data ------------------------------------------------------------------------

function v = indexersInvoke(a, x, n)
    %INDEXERSINVOKE Library value of Indexers.
k = size(x.Qa, 2);
data = zeros(0, 1);
for i = 1:k
    data = [data; double(a.basisVector(i))]; %#ok<AGROW>
end
for c = 1:k
    for r = 1:n
        data(end + 1, 1) = double(a.BasisMatrix(r, c)); %#ok<AGROW>
    end
end
v = nuga.validations.StorageValue(data);
end

function v = qaTimes(p, times)
    %QATIMES The entries of the basis of A, repeated for each accessor under test.
q = p.Qa.toColumnMajorArray();
v = nuga.validations.StorageValue(repmat(q(:), times, 1));
end

function v = basisVectorsInvoke(a, x)
    %BASISVECTORSINVOKE Library value of BasisVector, BasisVectors and GetEnumerator.
k = size(x.Qa, 2);
data = zeros(0, 1);
for i = 1:k
    data = [data; double(a.basisVector(i))]; %#ok<AGROW>
end
vs = a.basisVectors();
for j = 1:size(vs, 2)
    data = [data; double(vs(:, j))]; %#ok<AGROW>
end
b = a.BasisMatrix;    % Python: for v in a (iteration over the basis columns)
for j = 1:size(b, 2)
    data = [data; double(b(:, j))]; %#ok<AGROW>
end
v = nuga.validations.StorageValue(data);
end

function v = basisMatrixInvoke(a)
    %BASISMATRIXINVOKE Library value of GetBasisMatrix and GetWeightedBasisMatrix.
b = double(a.getBasisMatrix());
w = double(a.getWeightedBasisMatrix());
v = nuga.validations.StorageValue([b(:); w(:)]);
end

function v = basisMatrixTruth(p)
    %BASISMATRIXTRUTH Reference value of GetBasisMatrix and GetWeightedBasisMatrix.
q = p.Qa.toColumnMajorArray();
v = nuga.validations.StorageValue([q(:); q(:) * hiOf(p.Wa)]);
end

function d = rawOf(s)
    %RAWOF Stored basis and weight of a blade, for a comparison of the bits.
d = nuga.validations.SubspacesAccuracyEvaluator.raw(s);
end

function d = rawTruthOf(q, w)
    %RAWTRUTHOF Expected stored basis and weight.
d = nuga.validations.SubspacesAccuracyEvaluator.rawTruth(q, w);
end

function v = setSpaceInvoke(ev, a, x)
    %SETSPACEINVOKE Library value of SetSpace (all representations, with and without weight).
data = zeros(0, 1);
spaces = {ev.WittSpace, ev.CanonicalSpace, ev.SylvesterSpace};
for i = 1:numel(spaces)
    data = [data; rawOf(a.setSpace(spaces{i})); rawOf(a.setSpace(spaces{i}, x.S))]; %#ok<AGROW>
end
v = nuga.validations.StorageValue(data);
end

function v = setSpaceTruth(p, times)
    %SETSPACETRUTH Reference value of SetSpace (all representations, with and without weight) and related operations.
plain = rawTruthOf(p.Qa, hiOf(p.Wa));
weighted = rawTruthOf(p.Qa, hiOf(p.S));
v = nuga.validations.StorageValue(repmat([plain; weighted], times, 1));
end

function v = vectorTruth(p)
    %VECTORTRUTH Reference value of ToVector, ToVectorAsArray1D.
if gradeOf(p) == 1
    v = nuga.validations.MatrixValue(p.Qa.column(1).scale(p.Wa));
else
    v = nuga.validations.UndefinedValue('not a vector');
end
end

function v = bivectorMatrixTruth(p)
    %BIVECTORMATRIXTRUTH Reference value of GetBivectorMatrix.
if gradeOf(p) ~= 2
    v = nuga.validations.UndefinedValue('not a bivector');
    return;
end
u = p.Qa.column(1);
w = p.Qa.column(2);
m = u * w.transpose() - w * u.transpose();
v = nuga.validations.MatrixValue(m.scale(p.Wa));
end

function c = rootWeight(p)
% exp(log|wa| / k): the |weight|^(1/k) of each spanning vector.
c = nuga.validations.SubspacesAccuracyEvaluator.ddExp(nuga.validations.SubspacesAccuracyEvaluator.ddLog(abs(p.Wa)) ...
    / nuga.validations.DD.dd(gradeOf(p)));
end

function v = spanningTruth(p)
    %SPANNINGTRUTH Reference value of SpanningVectors.
k = gradeOf(p);
if k == 0
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
m = p.Qa.scale(rootWeight(p));
if hiOf(p.Wa) < 0.0
    m.A(:, k) = -m.A(:, k);
end
v = nuga.validations.MatrixValue(m);
end

function v = basisSubspacesTruth(p)
    %BASISSUBSPACESTRUTH Reference value of BasisVectorsAsSubspaces.
items = cell(1, gradeOf(p));
for j = 1:gradeOf(p)
    items{j} = nuga.validations.BladeValue.fromBasis(p.Qa.column(j), nuga.validations.DD.ONE, true);
end
v = nuga.validations.BladeListValue(items);
end

function v = spanningSubspacesTruth(p)
    %SPANNINGSUBSPACESTRUTH Reference value of SpanningVectorsAsSubspaces.
k = gradeOf(p);
if k == 0
    v = nuga.validations.BladeListValue({});
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
c = rootWeight(p);
items = cell(1, k);
for j = 1:k
    items{j} = nuga.validations.BladeValue.fromBasis(p.Qa.column(j), c, true);
end
v = nuga.validations.BladeListValue(items);
end

function v = dictionaryValue(terms, grade, n)
% The coefficients of a GetGaBasisScalarDictionary struct array on the mask order (NaN when a key is unknown).
masks = nuga.validations.KVector.layout(n, grade);
keyed = containers.Map('KeyType', 'char', 'ValueType', 'double');
for t = 1:numel(terms)
    keyed(['k', sprintf('%d,', sort(round(double(terms(t).Indices))))]) = double(terms(t).Value);
end
values = zeros(numel(masks), 1);
found = 0;
for i = 1:numel(masks)
    key = ['k', sprintf('%d,', nuga.validations.OracleKernels.maskIndices(masks(i)))];
    if isKey(keyed, key)
        values(i) = keyed(key);
        found = found + 1;
    end
end
if found == keyed.Count
    v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.fromReal(values));
else
    v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.fromReal(nan(numel(masks), 1)));
end
end

function v = dictionaryTruth(p, scale)
    %DICTIONARYTRUTH Reference value of GetGaBasisScalarDictionary, GetGaBasisScalarDictionary (scaled).
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
coefficients = kvA(p).scale(scale).Coefficients;
d = abs(double(coefficients));
threshold = p.Tol.Zero * max(d);
coefficients(~(d > threshold)) = nuga.validations.DD.ZERO;
v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.wrap(coefficients, numel(d), 1), absf(p.Wa) * absf(scale));
end

function v = filterTruth(p)
    %FILTERTRUTH Reference value of FilterBasisVectors.
k = gradeOf(p);
first = double(p.Qa.A(1, :));
kept = find(first(1:k) > 0.0);
q = nuga.validations.DDMatrix.wrap(p.Qa.A(:, kept), p.N, numel(kept));
if isempty(kept)
    q = nuga.validations.DDMatrix(p.N, 0);
end
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(q, p.Wa), absf(p.Wa));
end

% ---- Invariants ------------------------------------------------------------------------------

function v = pseudoscalarFactorTruth(p)
    %PSEUDOSCALARFACTORTRUTH Reference value of PseudoscalarScalingFactor.
if gradeOf(p) ~= p.N
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
v = nuga.validations.ScalarValue(nuga.validations.DD.dd(sign(hiOf(detOf(p.Qa)))) * p.Wa ...
    * sqrt(abs(gramDetA(p))));
end

function v = pseudoscalarOrientationTruth(p)
    %PSEUDOSCALARORIENTATIONTRUTH Reference value of PseudoscalarOrientation.
if gradeOf(p) ~= p.N
    v = nuga.validations.UndefinedValue('not a full-grade subspace');
    return;
end
v = nuga.validations.ScalarValue(nuga.validations.DD.dd(sign(hiOf(detOf(p.Qa)))), 1.0);
end

function d = crossDet(p, q)
    %CROSSDET Determinant of the cross Gram matrix of A and another basis of the same grade.
if gradeOf(p) == 0
    d = nuga.validations.DD.ONE;
    return;
end
m = p.Qa.transpose() * (p.M * q);
d = detOf(m);
end

function v = innerOtherTruth(p)
    %INNEROTHERTRUTH Reference value of InnerProduct (other grade).
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
k = gradeOf(p);
if p.Qc.Columns ~= k
    value = nuga.validations.DD.ZERO;
else
    value = nuga.validations.DD.dd(nuga.validations.SubspacesAccuracyEvaluator.reverseSign(k)) * p.Wa * p.Wc ...
        * crossDet(p, p.Qc);
end
v = nuga.validations.ScalarValue(value, absf(p.Wa) * absf(p.Wc) * gramScale(p, k));
end

function v = volumeTruth(p, effective)
    %VOLUMETRUTH Reference value of GetVolumeContractionFactor, GetEffectiveVolumeContractionFactor.
if degenerateA(p) || degenerate(p, p.Qb)
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
f = sqrt(abs(nuga.validations.SubspacesAccuracyEvaluator.gramDeterminant(p, p.Qb)) / abs(gramDetA(p)));
if effective
    v = nuga.validations.ScalarValue(abs(p.Wb / p.Wa) * f);
else
    v = nuga.validations.ScalarValue(f);
end
end

function d = overlapDet(p)
% det(qa'*qb) (1 for a scalar).
if gradeOf(p) == 0
    d = nuga.validations.DD.ONE;
    return;
end
m = p.Qa.transpose() * p.Qb;
d = detOf(m);
end

function v = volumeOverlapTruth(p)
    %VOLUMEOVERLAPTRUTH Reference value of GetVolumeOverlap.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
v = nuga.validations.ScalarValue(abs(overlapDet(p)), 1.0);
end

function v = bladeDistanceTruth(p)
    %BLADEDISTANCETRUTH Reference value of GetBladeDistance (same grade).
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
det = overlapDet(p);
d = p.Wa - p.Wb;
squared = d * d + nuga.validations.DD.dd(2.0) * p.Wa * p.Wb * (nuga.validations.DD.ONE - det);
v = nuga.validations.ScalarValue(sqrt(abs(squared)), absf(p.Wa) + absf(p.Wb));
end

function v = bladeDistanceOtherTruth(p)
    %BLADEDISTANCEOTHERTRUTH Reference value of GetBladeDistance (other grade).
if p.Qc.Columns == gradeOf(p)
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
v = nuga.validations.ScalarValue(sqrt(p.Wa * p.Wa + p.Wc * p.Wc));
end

function v = relativeScaleTruth(p, q, w)
    %RELATIVESCALETRUTH Reference value of GetRelativeScale (reversed) and related operations.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
if gradeOf(p) == 0
    v = nuga.validations.ScalarValue(p.Wa / w);
    return;
end
m = p.Qa.transpose() * q;
det = detOf(m);
if ~(abs(nuga.validations.DD.toDouble(det)) > 1e-8)
    v = [];
    return;
end
v = nuga.validations.ScalarValue(nuga.validations.DD.dd(sign(hiOf(det))) * p.Wa / w);
end

% ---- Angles ------------------------------------------------------------------------------------

function a = anglesOf(p)
% The principal angles of A and B (sym column), or [] (Python None) for an indefinite metric or a scalar.
a = p.cached('angles', @() computeAngles(p));
end

function a = computeAngles(p)
    %COMPUTEANGLES Principal angles between A and B; [] for an indefinite metric.
if ~p.Tol.Definite || gradeOf(p) == 0
    a = [];
    return;
end
a = nuga.validations.SubspacesAccuracyEvaluator.principalAngles(p.Qa, p.Qb);
end

function v = principalAnglesTruth(p)
    %PRINCIPALANGLESTRUTH Reference value of GetPrincipalAngles.
a = anglesOf(p);
if isempty(a)
    v = [];
    return;
end
v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.wrap(a, numel(a), 1), 1.0);
end

function s = chordalSq(a)
    %CHORDALSQ Sum of the squared sines of the angles.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
s = nuga.validations.DD.ZERO;
for i = 1:numel(a)
    s = s + sin(a(i)) ^ 2;
end
end

function v = angleTruth(p, which)
    %ANGLETRUTH Reference value of GetChordalDistance, GetGapDistance, GetGeodesicDistance and others.
a = anglesOf(p);
if isempty(a)
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
switch which
    case 'chordal'
        v = nuga.validations.ScalarValue(sqrt(chordalSq(a)), 1.0);
    case 'gap'
        v = nuga.validations.ScalarValue(sin(a(end)), 1.0);
    case 'geodesic'
        total = nuga.validations.DD.ZERO;
        for i = 1:numel(a)
            total = total + a(i) * a(i);
        end
        v = nuga.validations.ScalarValue(sqrt(total / nuga.validations.DD.dd(numel(a))), 1.0);
    otherwise   % 'frechet'
        v = nuga.validations.ScalarValue(chordalSq(a) / nuga.validations.DD.dd(2.0), 1.0);
end
end

% ---- Predicates --------------------------------------------------------------------------------

function [same, quantity] = spanTest(p, q)
    %SPANTEST Whether A and q span the same subspace, and the deciding residual.
k = gradeOf(p);
if k ~= q.Columns
    same = false;
    quantity = Inf;
    return;
end
if k == 0 || k == p.N
    same = true;
    quantity = 0.0;
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
cross = p.Qa.transpose() * q;
quantity = abs(nuga.validations.DD.toDouble(nuga.validations.DD.dd(k) - cross.frobeniusNormSquared())) / k;
same = quantity <= p.Tol.Geometric;
end

function v = spanDecision(p, q)
    %SPANDECISION Expected decision of IsSameSpan (other blade), IsSameSpan (scaled).
[same, quantity] = spanTest(p, q);
v = nuga.validations.SubspacesAccuracyEvaluator.decide(same, [quantity, p.Tol.Geometric]);
end

function s = orientationSign(p, q, w)
    %ORIENTATIONSIGN Relative orientation of A and the blade (q, w): -1, 0 or +1.
if gradeOf(p) == 0
    s = sign(hiOf(p.Wa)) * sign(hiOf(w));
    return;
end
m = p.Qa.transpose() * q;
s = sign(hiOf(p.Wa)) * sign(hiOf(w)) * sign(hiOf(detOf(m)));
end

function v = sameOriented(p, q, w)
    %SAMEORIENTED Expected decision: same span and same orientation.
[same, quantity] = spanTest(p, q);
k = gradeOf(p);
if k == 0 || k == p.N
    v = nuga.validations.SubspacesAccuracyEvaluator.decide(orientationSign(p, q, w) > 0.0);
    return;
end
v = nuga.validations.SubspacesAccuracyEvaluator.decide(same && orientationSign(p, q, w) > 0.0, ...
    [quantity, p.Tol.Geometric]);
end

function v = sameSubspace(p, q, w)
    %SAMESUBSPACE Expected decision: same oriented span and same weight.
oriented = sameOriented(p, q, w);
difference = abs(absf(p.Wa) - absf(w));
tolerance = p.Tol.Geometric * pmax(pmax(1.0, absf(p.Wa)), absf(w));
v = nuga.validations.SubspacesAccuracyEvaluator.decide(oriented.Value && difference <= tolerance, ...
    [oriented.Quantity, oriented.Threshold], [difference, tolerance]);
end

function v = relativeScaleDecision(p, q, w, negative)
    %RELATIVESCALEDECISION Expected decision of IsNegativeSubspace (reversed) and related operations.
[same, quantity] = spanTest(p, q);
if ~same
    v = nuga.validations.SubspacesAccuracyEvaluator.decide(false, [quantity, p.Tol.Geometric]);
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
lam = nuga.validations.DD.dd(orientationSign(p, q, w)) * abs(p.Wa / w);
if negative
    deviation = abs(nuga.validations.DD.toDouble(lam + nuga.validations.DD.ONE));
else
    deviation = abs(abs(nuga.validations.DD.toDouble(lam)) - 1.0);
end
v = nuga.validations.SubspacesAccuracyEvaluator.decide(deviation <= p.Tol.Geometric, [quantity, p.Tol.Geometric], ...
    [deviation, p.Tol.Geometric]);
end

function v = orthogonalTruth(p)
    %ORTHOGONALTRUTH Reference value of IsOrthogonalTo.
if gradeOf(p) == 0 || p.Qc.Columns == 0
    quantity = 0.0;
else
    m = p.Qa.transpose() * (p.M * p.Qc);
    quantity = m.Norm;
end
threshold = p.Tol.Geometric * p.Mu;
v = nuga.validations.SubspacesAccuracyEvaluator.decide(quantity < threshold, [quantity, threshold]);
end

function s = sigmaAB(p)
% The singular values of qa'*qb (the cosines of the principal angles).
s = p.cached('sigma_ab', @() nuga.validations.SubspacesAccuracyEvaluator.jacobiSingularValues(p.Qa.transpose() * p.Qb));
end

function v = isoclinicTruth(p)
    %ISOCLINICTRUTH Reference value of IsIsoclinicTo.
if gradeOf(p) == 0
    v = nuga.validations.SubspacesAccuracyEvaluator.decide(true);
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
sigma = sigmaAB(p);
quantity = nuga.validations.DD.toDouble(sigma(1) - sigma(end));
v = nuga.validations.SubspacesAccuracyEvaluator.decide(quantity < p.Tol.Geometric, [quantity, p.Tol.Geometric]);
end

function v = containsDecision(p, q)
    %CONTAINSDECISION Expected decision of Contains (factor of A).
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
r = q - p.Qa * (p.Qa.transpose() * q);
residual = r.Norm;
v = nuga.validations.SubspacesAccuracyEvaluator.decide(residual < p.Tol.Geometric, [residual, p.Tol.Geometric]);
end

function v = containsC(p)
    %CONTAINSC Expected decision: A contains C (cached).
v = p.cached('contains_c', @() containsDecision(p, p.Qc));
end

function v = containsVectorDecision(p, x)
    %CONTAINSVECTORDECISION Expected decision of ContainsVector (in the span), ContainsVector (ambient).
nrm = x.Norm;
if nrm == 0.0
    v = nuga.validations.SubspacesAccuracyEvaluator.decide(true);
    return;
end
if gradeOf(p) == 0
    v = nuga.validations.SubspacesAccuracyEvaluator.decide(false);
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
r = x - p.Qa * (p.Qa.transpose() * x);
residual = r.Norm;
v = nuga.validations.SubspacesAccuracyEvaluator.decide(residual <= p.Tol.Geometric * nrm, ...
    [residual / nrm, p.Tol.Geometric]);
end

% ---- Products ----------------------------------------------------------------------------------

function s = productScale(p)
    %PRODUCTSCALE Error unit of the products of A and C.
s = absf(p.Wa) * absf(p.Wc) * pmax(p.Mu, 1.0) ^ min(gradeOf(p), p.Qc.Columns);
end

function v = wedgeTruth(p)
    %WEDGETRUTH Reference value of GaOp, DirectSum.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(p.Qa.append(p.Qc), p.Wa * p.Wc), ...
    absf(p.Wa) * absf(p.Wc));
end

function v = directSumTwoTruth(p)
    %DIRECTSUMTWOTRUTH Reference value of DirectSum (two operands).
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
q = p.Qa.append(p.Qc);
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(q.append(p.Qb), ...
    p.Wa * p.Wc * p.Wb), absf(p.Wa) * absf(p.Wc) * absf(p.Wb));
end

function v = leftTruth(p)
    %LEFTTRUTH Reference value of LeftContraction, GaLcp.
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.SubspacesAccuracyEvaluator.leftContraction( ...
    p.M, p.Qa, p.Wa, kvC(p)), productScale(p));
end

function v = rightTruth(p)
    %RIGHTTRUTH Reference value of RightContraction, GaRcp.
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.SubspacesAccuracyEvaluator.rightContraction( ...
    p.M, p.Qa, p.Wa, p.Qc, p.Wc), productScale(p));
end

function v = symmetricTruth(p)
    %SYMMETRICTRUTH Reference value of SymmetricInnerProduct, GaFdp.
if gradeOf(p) <= p.Qc.Columns
    v = leftTruth(p);
else
    v = rightTruth(p);
end
end

function v = vectorContractionTruth(p, right)
    %VECTORCONTRACTIONTRUTH Reference value of VectorLeftContraction, VectorRightContraction.
x = kvA(p).contract(p.M * p.V);
if right
    if mod(gradeOf(p), 2) == 1
        x = x.scale(nuga.validations.DD.ONE);
    else
        x = x.scale(-nuga.validations.DD.ONE);
    end
end
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(x, absf(p.Wa) * p.Mu * p.V.Norm);
end

function v = signedA(p, factor)
    %SIGNEDA Reference blade factor*A.
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(kvA(p).scale(factor), absf(p.Wa) * absf(factor));
end

function v = hermitianConjugateTruth(p)
    %HERMITIANCONJUGATETRUTH Reference value of GaHermitianConjugate.
if degenerateA(p)
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
f = nuga.validations.DD.dd(nuga.validations.SubspacesAccuracyEvaluator.reverseSign(gradeOf(p)) * sign(hiOf(gramDetA(p))));
v = signedA(p, f * p.S);
end

function v = inverseTruth(p, scale)
    %INVERSETRUTH Reference value of GaInverse, GetReciprocalSubspace.
if degenerateA(p)
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
v = signedA(p, nuga.validations.DD.dd(nuga.validations.SubspacesAccuracyEvaluator.reverseSign(gradeOf(p))) * scale ...
    / magSq(p));
end

function v = hermitianInverseTruth(p)
    %HERMITIANINVERSETRUTH Reference value of GaHermitianInverse.
if degenerateA(p)
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
f = nuga.validations.DD.dd(nuga.validations.SubspacesAccuracyEvaluator.reverseSign(gradeOf(p)) * sign(hiOf(gramDetA(p))));
v = signedA(p, f * p.S / abs(magSq(p)));
end

function x = gaExpPart(a, which)
    %GAEXPPART One of the two outputs of gaExp.
[c, s] = a.gaExp();
if which == 1
    x = c;
else
    x = s;
end
end

function e = expPair(p)
% {cosine part, k-vector part} of exp(A) for a bivector A, or [] (Python None).
e = [];
if gradeOf(p) ~= 2
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
s = -magSq(p);
w2 = absf(p.Wa) ^ 2;
if ~(abs(nuga.validations.DD.toDouble(s)) > 1e-10 * w2)
    return;
end
alpha = sqrt(abs(s));
if hiOf(s) < 0.0
    [c, si] = nuga.validations.SubspacesAccuracyEvaluator.cosSin(alpha);
    e = {c, kvA(p).scale(si / alpha)};
    return;
end
ex = nuga.validations.SubspacesAccuracyEvaluator.ddExp(alpha);
ei = nuga.validations.DD.ONE / ex;
two = nuga.validations.DD.dd(2.0);
e = {(ex + ei) / two, kvA(p).scale((ex - ei) / (two * alpha))};
end

function v = expTruth(p, which)
    %EXPTRUTH Reference value of GaExp (scalar part), GaExp (bivector part).
if gradeOf(p) ~= 2
    v = nuga.validations.UndefinedValue('not a bivector');
    return;
end
e = expPair(p);
if isempty(e)
    v = [];
elseif which == 1
    v = nuga.validations.ScalarValue(e{1}, 1.0);
else
    v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(e{2}, absf(p.Wa));
end
end

% ---- Duals -------------------------------------------------------------------------------------

function s = dualScale(p)
    %DUALSCALE Error unit of the duals of A.
s = absf(p.Wa) * absf(p.S) * pmax(p.Mu, 1.0) ^ gradeOf(p);
end

function v = dualTruth(p)
    %DUALTRUTH Reference value of GaDual.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
f = nuga.validations.DD.dd(nuga.validations.SubspacesAccuracyEvaluator.reverseSign(p.N)) * p.S / detOf(p.M);
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth( ...
    nuga.validations.SubspacesAccuracyEvaluator.contractOntoPseudoscalar(p.M, p.Qa, p.Wa).scale(f), dualScale(p));
end

function v = hodgeUndualTruth(p)
    %HODGEUNDUALTRUTH Reference value of HodgeUndual.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
if mod(gradeOf(p), 2) == 1 && mod(p.N, 2) == 0
    f = -nuga.validations.DD.ONE * p.S;
else
    f = nuga.validations.DD.ONE * p.S;
end
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth( ...
    nuga.validations.SubspacesAccuracyEvaluator.hodgeDual(p.Qa, p.Wa).scale(f), dualScale(p));
end

function v = hodgeDataInvoke(a, n)
    %HODGEDATAINVOKE Library value of GetHodgeDualData.
[w, basis] = a.getHodgeDualData();
basis = double(basis);
if size(basis, 2) == 0
    b = nuga.validations.DDMatrix(n, 0);
else
    b = nuga.validations.DDMatrix.fromReal(basis);
end
v = nuga.validations.BladeValue(b.Rows, b.Columns, nuga.validations.KVector.pluckerOf(b, nuga.validations.DD.dd(double(w))));
end

function v = hyperplaneNormalTruth(p)
    %HYPERPLANENORMALTRUTH Reference value of GetEuclideanOrientedHyperplaneNormal.
x = nuga.validations.SubspacesAccuracyEvaluator.hodgeDual(p.Qh, p.Wh);
v = nuga.validations.MatrixValue(nuga.validations.DDMatrix.wrap(x.Coefficients, x.Count, 1));
end

function v = notHyperplaneTruth(p)
    %NOTHYPERPLANETRUTH Reference value of GetEuclideanOrientedHyperplaneNormal (not a hyperplane).
if gradeOf(p) == p.N - 1
    v = [];
else
    v = nuga.validations.UndefinedValue('not a hyperplane');
end
end

function v = complementTruth(p)
    %COMPLEMENTTRUTH Reference value of Complement.
if degenerateA(p)
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
k = gradeOf(p);
mq = p.M * p.Qa;
all = mq.append(nuga.validations.DDMatrix.identity(p.N)).orthonormalize();
complement = all.subColumns(k + 1, all.Columns - k);
if complement.Columns ~= p.N - k
    v = [];
    return;
end
if k > 0 && complement.Columns > 0
    m = p.Qa.append(complement);
    if hiOf(detOf(m)) < 0.0
        complement.A(:, 1) = -complement.A(:, 1);
    end
end
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(complement, p.S), absf(p.S));
end

% ---- Join and meet -----------------------------------------------------------------------------

function q = joinAB(p)
    %JOINAB Basis of the join of A and B (cached).
q = p.cached('join', @() nuga.validations.SubspacesAccuracyEvaluator.joinBasis(p.Qa, p.Qb));
end

function q = meetAB(p)
    %MEETAB Basis of the meet of A and B (cached).
q = p.cached('meet', @() nuga.validations.SubspacesAccuracyEvaluator.meetBasis(p.Qa, p.Qb));
end

function v = joinTruth(p)
    %JOINTRUTH Reference value of Join, Union.
q = joinAB(p);
if isempty(q)
    v = [];
    return;
end
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(q, nuga.validations.DD.ONE), ...
    1.0, true);
end

function v = meetTruth(p)
    %MEETTRUTH Reference value of Meet, Intersection.
q = meetAB(p);
if isempty(q)
    v = [];
    return;
end
if q.Columns == 0
    v = nuga.validations.SubspacesAccuracyEvaluator.zeroBladeTruth(1.0);
else
    v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(q, nuga.validations.DD.ONE), ...
        1.0, true);
end
end

function v = symmetricDifferenceTruth(p)
    %SYMMETRICDIFFERENCETRUTH Reference value of SymmetricDifference.
join = joinAB(p);
meet = meetAB(p);
if isempty(join) || isempty(meet)
    v = [];
    return;
end
ONE = nuga.validations.DD.ONE;
if meet.Columns == 0
    v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(join, ONE), 1.0, true);
    return;
end
if join.Columns == meet.Columns
    v = nuga.validations.SubspacesAccuracyEvaluator.zeroBladeTruth(1.0);
    return;
end
rest = join - meet * (meet.transpose() * join);
u = nuga.validations.SubspacesAccuracyEvaluator.jacobiSvd(rest);
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of( ...
    u.subColumns(1, join.Columns - meet.Columns), ONE), 1.0, true);
end

% ---- Projections -------------------------------------------------------------------------------

function v = withProjector(p, f)
    %WITHPROJECTOR Reference value that needs the projector on A; [] when A is null.
pr = projectorA(p);
if isempty(pr)
    v = [];
else
    v = f(pr);
end
end

function v = rejectTruth(p)
    %REJECTTRUTH Reference value of RejectVector.
pr = projectorA(p);
if isempty(pr)
    v = [];
    return;
end
rejection = p.V - pr * p.V;
if rejection.Norm <= 1e-8 * p.V.Norm
    v = [];
    return;
end
v = nuga.validations.MatrixValue(rejection, p.V.Norm);
end

function m = complementOf(pr, n)
% I - P, or [] for no projector.
if isempty(pr)
    m = [];
else
    m = nuga.validations.DDMatrix.identity(n) - pr;
end
end

function m = reflectionOf(pr, n)
% 2P - I, or [] for no projector (Python reflection).
if isempty(pr)
    m = [];
else
    m = pr.scale(nuga.validations.DD.dd(2.0)) - nuga.validations.DDMatrix.identity(n);
end
end

function v = mappedTruth(mp, q, w, rankTol, zeroOnRankLoss)
    %MAPPEDTRUTH Reference value of ProjectSubspace, RejectSubspace, ReflectSubspace and others.
if nargin < 5
    zeroOnRankLoss = false;
end
if isempty(mp)
    v = [];
    return;
end
image = mp * q;
scale = abs(nuga.validations.DD.toDouble(w)) * pmax(mp.Norm, 1.0) ^ q.Columns;
kind = nuga.validations.SubspacesAccuracyEvaluator.imageRank(image, rankTol);
switch kind
    case nuga.validations.SubspacesAccuracyEvaluator.FULL
        v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(image, w), scale);
    case nuga.validations.SubspacesAccuracyEvaluator.EXACT_LOSS
        if zeroOnRankLoss
            v = nuga.validations.SubspacesAccuracyEvaluator.zeroBladeTruth(scale);
        else
            v = [];
        end
    otherwise
        v = [];
end
end

function v = mirrorTruth(p, sgn, rankTol)
    %MIRRORTRUTH Reference value of ReflectInSubspace and related operations.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
v = mappedTruth(reflectionOf(projectorB(p), p.N), p.Qa, nuga.validations.DD.dd(sgn) * p.Wa, rankTol);
end

function m = hyperplaneMap(p, factor)
    %HYPERPLANEMAP I - factor * n*(M*n).' / <n, n>: the projection (1) or the reflection (2) at a hyperplane.
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
mn = p.M * p.Normal;
nn = p.Normal.transpose() * mn;
outer = p.Normal * mn.transpose();
m = nuga.validations.DDMatrix.identity(p.N) - outer.scale(factor / nn.A(1, 1));
end

function d = selector(sz, count, first)
    %SELECTOR Diagonal 0/1 matrix that clears the first or the last rows.
values = ones(sz, 1);
for i = 0:sz - 1
    if first
        drop = i < count;
    else
        drop = i >= sz - count;
    end
    if drop
        values(i + 1) = 0.0;
    end
end
d = nuga.validations.DDMatrix.fromReal(diag(values));
end

% ---- Coordinates -------------------------------------------------------------------------------

function v = reciprocalBasisTruth(p)
    %RECIPROCALBASISTRUTH Reference value of GetReciprocalBasis.
if gradeOf(p) == 0 || degenerateA(p)
    v = [];
    return;
end
gram = p.Qa.transpose() * (p.M * p.Qa);
x = gram.solve(p.Qa.transpose());
v = nuga.validations.MatrixValue(x.transpose());
end

% ---- Factorisation -----------------------------------------------------------------------------

function v = factored(f, scale)
    %FACTORED Reference value of a factorization; [] when the factor does not exist.
if isempty(f)
    v = [];
else
    v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(f, scale);
end
end

function v = factorOtherTruth(p)
    %FACTOROTHERTRUTH Reference value of FactorOut (other blade).
containment = containsC(p);
if containment.Ambiguous
    v = [];
    return;
end
if ~containment.Value || p.Qc.Columns > gradeOf(p)
    v = nuga.validations.UndefinedValue('not contained');
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
v = factored(nuga.validations.SubspacesAccuracyEvaluator.factorTruth(p.Qa, p.Wa, p.Qc, p.Wc), absf(p.Wa / p.Wc));
end

function v = factorVectorTruth(p)
    %FACTORVECTORTRUTH Reference value of FactorOutVector.
if gradeOf(p) == 0
    v = nuga.validations.UndefinedValue('scalar subspace');
    return;
end
v = factored(nuga.validations.SubspacesAccuracyEvaluator.factorTruth(p.Qa, p.Wa, p.InSpan, nuga.validations.DD.ONE), ...
    absf(p.Wa) / p.InSpan.Norm);
end

function v = factorOutsideTruth(p)
    %FACTOROUTSIDETRUTH Reference value of FactorOutVector (vector outside).
if gradeOf(p) == p.N
    v = [];
    return;
end
d = containsVectorDecision(p, p.V);
if d.Value || d.Ambiguous
    v = [];
    return;
end
v = nuga.validations.UndefinedValue('vector not in the subspace');
end

function v = factorProjectionTruth(p)
    %FACTORPROJECTIONTRUTH Reference value of FactorOutProjectionOfVector.
if gradeOf(p) == 0
    v = nuga.validations.UndefinedValue('scalar subspace');
    return;
end
pr = projectorA(p);
if isempty(pr)
    v = [];
    return;
end
projected = pr * p.V;
v = factored(nuga.validations.SubspacesAccuracyEvaluator.factorTruth(p.Qa, p.Wa, projected, nuga.validations.DD.ONE), ...
    absf(p.Wa) / projected.Norm);
end

function v = inverseProjectionTruth(p)
    %INVERSEPROJECTIONTRUTH Reference value of InverseProjectionOfVector.
if gradeOf(p) == 0
    v = [];
    return;
end
pr = projectorA(p);
if isempty(pr)
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
u = pr * p.V;
uu = u.transpose() * (p.M * u);
q = uu.A(1, 1);
un = u.Norm;
if ~(abs(nuga.validations.DD.toDouble(q)) > 1e-8 * p.Mu * un * un)
    v = [];
    return;
end
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(u, nuga.validations.DD.ONE / q), ...
    un / abs(nuga.validations.DD.toDouble(q)));
end

function x = decomposePart(a, v, c, which)
    %DECOMPOSEPART One of the two components returned by decompose.
[first, second] = a.decompose(v, c);
if which == 1
    x = first;
else
    x = second;
end
end

function d = decomposeTruth(p)
% {component in A, component in C} of v, or [] (Python None).
d = [];
qa = p.Qa;
qb = p.Qc;
ka = qa.Columns;
kb = qb.Columns;
if ka == 0 || kb == 0 || ka + kb > p.N
    return;
end
all = qa.append(qb);
system = all.transpose() * (p.M * all);
singular = svd(system.toReal());
if ~(singular(end) > 1e-8 * singular(1))
    return;
end
coefficients = system.solve(all.transpose() * (p.M * p.V));
xa = nuga.validations.DDMatrix.wrap(coefficients.A(1:ka, :), ka, 1);
xb = nuga.validations.DDMatrix.wrap(coefficients.A(ka + 1:ka + kb, :), kb, 1);
d = {qa * xa, qb * xb};
end

function v = decomposeOracle(p, first)
    %DECOMPOSEORACLE Reference components of a vector in A and C.
if gradeOf(p) > 0 && p.Qc.Columns > 0 && gradeOf(p) + p.Qc.Columns > p.N
    v = nuga.validations.UndefinedValue('the subspaces intersect');
    return;
end
d = decomposeTruth(p);
if isempty(d)
    v = [];
elseif first
    v = nuga.validations.MatrixValue(d{1}, p.V.Norm);
else
    v = nuga.validations.MatrixValue(d{2}, p.V.Norm);
end
end

function v = leastSquaresTruth(p)
    %LEASTSQUARESTRUTH Reference value of SolveConstrainedLeastSquares.
if gradeOf(p) == 0
    v = nuga.validations.MatrixValue(nuga.validations.DDMatrix(p.N, 1), p.V.Norm);
    return;
end
aq = p.Map * p.Qa;
gram = aq.transpose() * aq;
z = gram.solve(aq.transpose() * p.V);
v = nuga.validations.MatrixValue(p.Qa * z);
end

function v = totalLeastSquaresTruth(p)
    %TOTALLEASTSQUARESTRUTH Reference value of SolveConstrainedTotalLeastSquares.
k = gradeOf(p);
if k == 0
    v = [];
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
augmented = append(p.Map * p.Qa, p.V);
[~, sigma, vv] = nuga.validations.SubspacesAccuracyEvaluator.jacobiSvd(augmented);
last = k + 1;
if numel(sigma) > 1 && ~(nuga.validations.DD.toDouble(sigma(last - 1) - sigma(last)) > 1e-8 * nuga.validations.DD.toDouble(sigma(1)))
    v = [];
    return;
end
vLast = vv.A(last, last);
if ~(abs(nuga.validations.DD.toDouble(vLast)) > 1e-8)
    v = nuga.validations.UndefinedValue('v_last ≈ 0');
    return;
end
z = nuga.validations.DDMatrix.wrap(-vv.A(1:k, last) / vLast, k, 1);
v = nuga.validations.MatrixValue(p.Qa * z);
end

% ---- Interpolation -----------------------------------------------------------------------------

function v = slerpTruth(p, t)
    %SLERPTRUTH Reference value of Slerp.
k = gradeOf(p);
if t <= p.Tol.Zero
    v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(kvA(p), absf(p.Wa));
    return;
end
if t >= 1.0 - p.Tol.Zero
    v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(kvB(p), absf(p.Wb));
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
dd = @nuga.validations.DD.dd;
ddLog = @nuga.validations.SubspacesAccuracyEvaluator.ddLog;
magnitude = nuga.validations.SubspacesAccuracyEvaluator.ddExp(dd(1.0 - t) * ddLog(abs(p.Wa)) + dd(t) * ddLog(abs(p.Wb)));
signA = sign(hiOf(p.Wa));
signB = sign(hiOf(p.Wb));
if k == 0
    if signA == signB || t < 0.5
        scalarSign = signA;
    else
        scalarSign = signB;
    end
    v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.scalar(p.N, ...
        dd(scalarSign) * magnitude), nuga.validations.DD.toDouble(magnitude));
    return;
end
[u, sigma, vv] = nuga.validations.SubspacesAccuracyEvaluator.jacobiSvd(p.Qa.transpose() * p.Qb);
sd = double(sigma);
if any(~(sd > 1e-6))
    v = [];
    return;
end
ua = p.Qa * u;
w = p.Qb * vv;
basis = sym(zeros(p.N, k));
for j = 1:k
    uaj = ua.column(j);
    wj = w.column(j) - uaj.scale(sigma(j));
    ww = wj.transpose() * wj;
    sinTheta = sqrt(ww.A(1, 1));
    if logical(sinTheta == 0)
        col = uaj;
    else
        theta = nuga.validations.SubspacesAccuracyEvaluator.ddAtan2(sinTheta, sigma(j));
        [c, s] = nuga.validations.SubspacesAccuracyEvaluator.cosSin(dd(t) * theta);
        col = uaj.scale(c) + wj.scale(s / sinTheta);
    end
    basis(:, j) = col.A(:, 1);
end
basis = nuga.validations.DDMatrix.wrap(basis, p.N, k);
orientationA = signA * sign(hiOf(detOf(u)));
orientationB = signB * sign(hiOf(detOf(vv)));
if orientationA == orientationB || t < 0.5
    sgn = orientationA;
else
    sgn = orientationB;
end
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(basis, dd(sgn) * magnitude), ...
    nuga.validations.DD.toDouble(magnitude));
end

function v = karcherTruth(p)
    %KARCHERTRUTH Reference value of GetKarcherMean (span).
k = gradeOf(p);
if k == 0 || k == p.N
    v = [];
    return;
end
sigma = sigmaAB(p);
if ~(nuga.validations.DD.toDouble(sigma(end)) > 1e-3)
    v = [];
    return;
end
q = nuga.validations.SubspacesAccuracyEvaluator.karcherSpan({p.Qa, p.Qb, p.Qa});
if isempty(q)
    v = [];
else
    v = nuga.validations.SpanValue(q, false);
end
end

function x = alignPart(a, target)
% The aligned blade of alignWithBasis(k) (target a number) or alignWithSubspace(target).
if isnumeric(target)
    [x, ~] = a.alignWithBasis(target);
else
    [x, ~] = a.alignWithSubspace(target);
end
end

function v = alignTruth(p, toSubspace)
    %ALIGNTRUTH Reference value of AlignWithBasis (aligned blade), AlignWithSubspace (aligned blade).
if gradeOf(p) == 0
    v = [];
    return;
end
if ~p.Tol.Euclidean
    v = nuga.validations.UndefinedValue('Euclidean metrics only');
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
if toSubspace
    q = p.Qb;
else
    q = nuga.validations.DDMatrix.identity(p.N).subColumns(1, gradeOf(p));
end
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(q, abs(p.Wa)), absf(p.Wa), true);
end

function v = alignmentConsistency(ev, a, target, x)
    %ALIGNMENTCONSISTENCY Distance between the aligned blade and the blade mapped by the returned similitude.
if isnumeric(target)
    [aligned, similitude] = a.alignWithBasis(target);
else
    [aligned, similitude] = a.alignWithSubspace(target);
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
mp = double(similitude.getSimilarityMatrix());
image = nuga.validations.KVector.of(nuga.validations.DDMatrix.fromReal(mp) * nuga.validations.DDMatrix.fromReal(x.Qa), x.Wa);
actual = ev.blade(aligned);
truth = nuga.validations.BladeValue(image.Dimensions, image.Grade, image.Coefficients);
v = nuga.validations.ScalarValue(nuga.validations.DD.dd(truth.compare(actual).Error));
end

function v = consistencyTruth(p)
    %CONSISTENCYTRUTH Reference value of AlignWithBasis (consistency with the similitude) and related operations.
if gradeOf(p) == 0
    v = [];
    return;
end
if ~p.Tol.Euclidean
    v = nuga.validations.UndefinedValue('Euclidean metrics only');
    return;
end
v = nuga.validations.ResidualValue(@consistencyResidual, 'aligned blade = S(A)');
end

function s = consistencyResidual(actual)
    %CONSISTENCYRESIDUAL The library value is itself the error.
if isa(actual, 'nuga.validations.ScalarValue')
    s = nuga.validations.Score(nuga.validations.DD.toDouble(actual.Value));
else
    s = nuga.validations.Score(Inf, 'unexpected output');
end
end

% ---- Arithmetic --------------------------------------------------------------------------------

function v = scaledTruth(p, factor)
    %SCALEDTRUTH Reference value of operator + (unary), operator − (unary), Negative and others.
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(kvA(p).scale(factor), absf(p.Wa) * absf(factor));
end

function v = sumTruth(p, other, parallel, sgn)
    %SUMTRUTH Reference value of AddSubspace (parallel blade), SubtractSubspace (parallel blade).
k = gradeOf(p);
allowed = any(k == [0, 1, p.N - 1, p.N]) || parallel;
if ~allowed
    v = nuga.validations.UndefinedValue('non-parallel blades of an intermediate grade');
    return;
end
a = kvA(p);
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(a.add(other, sgn), other.Norm + a.Norm);
end

function tf = nearSpanThreshold(p)
    %NEARSPANTHRESHOLD True when A and B are so close to the span tolerance that either result is right.
[~, q] = spanTest(p, p.Qb);
tf = 1e-2 * p.Tol.Geometric <= q && q <= 1e2 * p.Tol.Geometric;
end

function v = otherSum(p, sgn)
    %OTHERSUM Reference value of A + factor*B.
if nearSpanThreshold(p)
    v = [];
    return;
end
same = spanTest(p, p.Qb);
v = sumTruth(p, kvB(p), same, sgn);
end

function v = scalarSum(p, value)
    %SCALARSUM Reference value of the sum of A and a scalar.
if gradeOf(p) == 0
    v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.scalar(p.N, value), ...
        absf(p.Wa) + absf(p.S));
else
    v = nuga.validations.UndefinedValue('a scalar added to a blade of positive grade');
end
end

function v = vectorSum(p, signA, signV)
    %VECTORSUM Reference value of the sum of A and a vector.
if gradeOf(p) ~= 1
    v = nuga.validations.UndefinedValue('a vector added to a blade that is not a vector');
    return;
end
g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
x = p.Qa.column(1).scale(nuga.validations.DD.dd(signA) * p.Wa) + p.V.scale(nuga.validations.DD.dd(signV));
v = nuga.validations.SubspacesAccuracyEvaluator.bladeTruth(nuga.validations.KVector.of(x, nuga.validations.DD.ONE), ...
    absf(p.Wa) + p.V.Norm);
end
