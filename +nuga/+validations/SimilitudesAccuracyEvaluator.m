classdef SimilitudesAccuracyEvaluator < nuga.validations.AccuracyEvaluatorBase
    %SIMILITUDESACCURACYEVALUATOR Oracle accuracy evaluator for the shared similitude API (port of validations/similitudes_oracle.py).
    %   Port of Similitudes/SimilitudesAccuracyEvaluator.cs. WittSimilitude, SylvesterSimilitude
    %   and CanonicalSimilitude are contestants on equal terms, each scored against a
    %   double-double oracle (vpa, nuga.validations.DD) that evaluates the defining formula of
    %   every operation (reflection chains, conjugations, outermorphisms, spans, decisions,
    %   eigen-structure and logarithms). For the Euclidean metric EuclideanSimilitude joins them
    %   and shares the canonical frame (the identity metric of its space is the canonical metric
    %   of that configuration).
    %
    %   Strata: generic inputs (normals with |<v,v>| >= 0.1*|v|^2, blades with a
    %   well-conditioned metric Gram matrix), near-null inputs (normals with |<v,v>|/|v|^2
    %   between 1e-9 and 1e-3; indefinite metrics only), and wide-range inputs.
    %
    %   Needs the Symbolic Math Toolbox (the oracle); the nuga library never does.
    %
    %   e = nuga.validations.SimilitudesAccuracyEvaluator(wittSpace, spaceName = '', trials = 200, seed = 42)
    %   e.run()                     % prints the startup notes and the report through e.Out
    %   e.failures()                % struct array (Operation, Contestant, Summary)
    %   e.replayTrial(name, trial)  % trial is 0-based, as in the report
    %   evaluators = nuga.validations.SimilitudesAccuracyEvaluator.runFullBenchmarks(trials, seed, minDim, maxDim)
    %   bad = nuga.validations.SimilitudesAccuracyEvaluator.cli('Trials', 50, 'Min', 2, 'Max', 6)
    %
    %   runFullBenchmarks and cli are MATLAB additions: similitudes_oracle.py has no
    %   run_full_benchmarks, so 'python -m nuga.validations similitudes-oracle' fails with an
    %   AttributeError (PYTHON_FINDINGS.md). They follow SpacesAccuracyEvaluator.run_full_benchmarks.
    %
    %   Not ported, because the API has no counterpart: the output-buffer and aliased overloads
    %   of MapVector and MapColumnVectors (the methods allocate their results).
    %
    %   Problem fields (ProblemRecord, Python names in parentheses): NormalsA (normals_a), ScaleA,
    %   NormalsB, ScaleB, NormalsRotor, ScaleRotor, Vector, Columns, HyperplaneNormal,
    %   SubspaceBasis, SubspaceWeight, InvariantBasis, Bivector, NewScale, Index (1-based here:
    %   the column of NormalsA whose mirror GetReflectionHyperplane uses) and, outside the kind
    %   table, NullNormal (null_normal, [] for None), which is transported with the frame but not
    %   perturbed. Python's s[j] and iter(s) are the columns of ReflectionVectorsMatrix.

    properties (Constant)
        STRATA = {'generic', 'near-null', 'wide-range'}
        GENERIC_NORM_RATIO = 0.1    % |<v,v>| / |v|^2 of a generic normal
        GENERIC_GRAM_RATIO = 0.1    % smallest singular value of the metric Gram matrix of a generic blade basis
    end

    properties (Constant, Hidden)
        KINDS = struct('NormalsA', 'columns', 'ScaleA', 'scalar', 'NormalsB', 'columns', 'ScaleB', 'scalar', ...
            'NormalsRotor', 'columns', 'ScaleRotor', 'scalar', 'Vector', 'columns', 'Columns', 'columns', ...
            'HyperplaneNormal', 'columns', 'SubspaceBasis', 'columns', 'SubspaceWeight', 'scalar', ...
            'InvariantBasis', 'columns', 'Bivector', 'skew', 'NewScale', 'scalar', 'Index', 'fixed')  % Python _KINDS
        VECTORS = {'Vector', 'HyperplaneNormal'}    % Python _VECTORS
    end

    properties (SetAccess = protected)
        WittSpace
        CanonicalSpace
        SylvesterSpace
        WittFrame
        CanonicalFrame
        StartupNotes = {}
        IsEuclideanMetric       % the canonical metric is the identity
        EuclideanSpace = []     % nuga.EuclideanQuadraticSpace.euclidean(n) for a Euclidean metric, else []
        HasPositive             % the canonical metric has a positive diagonal entry
        HasNegative             % the canonical metric has a negative diagonal entry
    end

    properties (Dependent)
        IsIndefinite
    end

    properties (Hidden, SetAccess = protected)
        Tol                     % nuga.validations.SimilitudeTolerances (Python _tol)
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
            %   csvPath = [], out = print): the run_full_benchmarks of SpacesAccuracyEvaluator
            %   (similitudes_oracle.py has none; see AccuracyEvaluatorBase.runOracleBenchmarks).
            if nargin < 1 || isempty(trials), trials = 200; end
            if nargin < 2 || isempty(seed), seed = 42; end
            if nargin < 3 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 4 || isempty(maxDimensions), maxDimensions = 7; end
            if nargin < 5, csvPath = []; end
            if nargin < 6, out = []; end
            evaluators = nuga.validations.AccuracyEvaluatorBase.runOracleBenchmarks( ...
                'nuga.validations.SimilitudesAccuracyEvaluator', trials, seed, minDimensions, maxDimensions, csvPath, out);
        end

        function bad = cli(varargin)
            %CLI python -m nuga.validations similitudes-oracle (MATLAB addition): 'Trials' (1000), 'Seed' (42), 'Min' (2), 'Max' (8).
            %   Prints 'similitudes-oracle: N unexpected failures' and returns N (see
            %   AccuracyEvaluatorBase.oracleCli). The Python command fails (no run_full_benchmarks).
            bad = nuga.validations.AccuracyEvaluatorBase.oracleCli('nuga.validations.SimilitudesAccuracyEvaluator', ...
                'similitudes-oracle', varargin{:});
        end
    end

    methods
        function obj = SimilitudesAccuracyEvaluator(wittSpace, spaceName, trials, seed)
            %SIMILITUDESACCURACYEVALUATOR SimilitudesAccuracyEvaluator(wittSpace, spaceName = '', trials = 200, seed = 42).
            if nargin < 2 || isempty(spaceName), spaceName = ''; end
            if nargin < 3 || isempty(trials), trials = 200; end
            if nargin < 4 || isempty(seed), seed = 42; end
            obj@nuga.validations.AccuracyEvaluatorBase('Similitudes', ...
                nuga.validations.OracleCommon.configurationNameOf(wittSpace, spaceName), wittSpace.Dimensions, trials, seed);
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            obj.WittSpace = wittSpace;
            obj.CanonicalSpace = wittSpace.toCanonicalSpace();
            obj.SylvesterSpace = wittSpace.toSylvesterSpace();
            n = obj.Dimensions;
            identity = eye(n);
            wittD = double(wittSpace.getMetricWeightedColumnVectors(identity));
            canonicalD = double(obj.CanonicalSpace.getMetricWeightedColumnVectors(identity));
            wittMetric = nuga.validations.DDMatrix.fromReal(wittD);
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
            sylvesterMetric = nuga.validations.DDMatrix.fromReal(obj.SylvesterSpace.getMetricWeightedColumnVectors(identity));
            d = nuga.validations.DDMatrix.relativeDistance(sylvesterMetric, wittMetric);
            if d > 0.0
                obj.StartupNotes{end + 1} = sprintf(['[%s] note: the Sylvester metric differs from the Witt metric by ', ...
                    '%.3E (relative); this rounding is charged to Sylvester''s algorithmic error.'], obj.ConfigurationName, d);
            end
            obj.IsEuclideanMetric = isequal(canonicalD, identity);
            if obj.IsEuclideanMetric
                obj.EuclideanSpace = nuga.EuclideanQuadraticSpace.euclidean(n);
            else
                obj.EuclideanSpace = [];
            end
            t = wittSpace.Tolerances;
            obj.Tol = nuga.validations.SimilitudeTolerances(t.Zero, t.Geometric, t.Equivalence, t.Rank);
            dg = diag(canonicalD);
            obj.HasPositive = any(dg > 0.0);
            obj.HasNegative = any(dg < 0.0);
            obj.ContestantList = {
                nuga.validations.Contestant('Witt', 'W', obj.WittFrame, wittSpace), ...
                nuga.validations.Contestant('Sylvester', 'S', obj.WittFrame, obj.SylvesterSpace), ...
                nuga.validations.Contestant('Canonical', 'C', obj.CanonicalFrame, obj.CanonicalSpace)};
            if ~isempty(obj.EuclideanSpace)
                obj.ContestantList{end + 1} = nuga.validations.Contestant('Euclidean', 'E', obj.CanonicalFrame, ...
                    obj.EuclideanSpace);
            end
            obj.CatalogList = obj.buildCatalog();
        end

        function tf = get.IsIndefinite(obj)
            tf = obj.HasPositive && obj.HasNegative;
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
            %GENERATE The trial input in the home frame for stratum 0 (generic), 1 (near-null) or 2 (wide-range).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = obj.Dimensions;
            normalsA =obj.normalsMatrix(random, home, stratum, random.next(n + 2));
            normalsB = obj.normalsMatrix(random, home, stratum, random.next(n + 2));
            normalsRotor = obj.rotorNormals(random, home, stratum, random.next(floor(n / 2) + 1));
            vector = obj.uniform(random);
            columns = zeros(n, min(n, 3));
            for j = 1:size(columns, 2)
                columns(:, j) = obj.uniform(random);
            end
            if stratum == 2
                vector = vector * nuga.validations.SimilitudesAccuracyEvaluator.wideScale(random, 60.0);
                columns = columns * nuga.validations.SimilitudesAccuracyEvaluator.wideScale(random, 50.0);
            end
            bivector = zeros(n, n);
            if stratum == 2
                bivectorScale = nuga.validations.SimilitudesAccuracyEvaluator.wideScale(random, 50.0);
            else
                bivectorScale = 1.0;
            end
            for j = 2:n
                for i = 1:j - 1
                    value = bivectorScale * (2.0 * random.nextDouble() - 1.0);
                    bivector(i, j) = value;
                    bivector(j, i) = -value;
                end
            end
            values = struct();
            values.NormalsA = normalsA;
            values.ScaleA = obj.scale(random, stratum);
            values.NormalsB = normalsB;
            values.ScaleB = obj.scale(random, stratum);
            values.NormalsRotor = normalsRotor;
            values.ScaleRotor = obj.scale(random, stratum, true);
            values.Vector = vector;
            values.Columns = columns;
            values.HyperplaneNormal = obj.normal(random, home, stratum);
            if obj.IsIndefinite
                nullNormal = obj.nullDirection(random, home);
            else
                nullNormal = [];
            end
            values.SubspaceBasis = obj.subspaceBasis(random, home, stratum);
            values.SubspaceWeight = obj.scale(random, 0);
            values.InvariantBasis = obj.invariantBasis(home, normalsA);
            values.Bivector = bivector;
            values.NewScale = obj.scale(random, stratum);
            values.Index = random.next(max(1, size(normalsA, 2))) + 1;   % 1-based (Python: 0-based)
            x = nuga.validations.ProblemRecord(nuga.validations.SimilitudesAccuracyEvaluator.KINDS, values, [], [], ...
                nuga.validations.SimilitudesAccuracyEvaluator.VECTORS);
            x.setField('NullNormal', nullNormal);
        end

        % The optional null normal is kept outside the kind table: it transports with the frame but is not perturbed.

        function p = toProblem(obj, x, frame)
            %TOPROBLEM x.toProblem(frame, Tol), plus the null normal as an n x 1 DDMatrix ([] for none).
            p = x.toProblem(frame, obj.Tol);
            if isempty(x.NullNormal)
                p.setField('NullNormal', []);
            else
                p.setField('NullNormal', nuga.validations.DDMatrix.fromVector(x.NullNormal));
            end
        end

        function q = transport(~, p, source, target)
            %TRANSPORT p.transport(source, target), and the null normal moved by the frame change.
            q = p.transport(source, target);
            if isempty(p.NullNormal)
                q.setField('NullNormal', []);
            else
                q.setField('NullNormal', source.transportTo(target) * p.NullNormal);
            end
        end

        function r = round(~, p)
            %ROUND p.round(), and the null normal rounded to a double column.
            r = p.round();
            if isempty(p.NullNormal)
                r.setField('NullNormal', []);
            else
                r.setField('NullNormal', p.NullNormal.toRealVector());
            end
        end

        function q = perturb(~, p, random, delta)
            %PERTURB p.perturb(random, delta); the null normal is not perturbed.
            q = p.perturb(random, delta);
            q.setField('NullNormal', p.NullNormal);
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
            s = nuga.validations.SimilitudesAccuracyEvaluator.STRATA;
        end

        function c = catalogImpl(obj)
            %CATALOGIMPL The operation catalog (property Catalog).
            c = obj.CatalogList;
        end

        function t = coveredApiTypesImpl(~)
            %COVEREDAPITYPESIMPL Classes whose public methods the API coverage report counts.
            t = {'nuga.QuadraticSimilitude'};
        end

        % ------------------------------------------------------------ generation helpers

        function u = uniform(obj, random)
            %UNIFORM n x 1 vector of 2u - 1 draws.
            u = zeros(obj.Dimensions, 1);
            for i = 1:obj.Dimensions
                u(i) = 2.0 * random.nextDouble() - 1.0;
            end
        end

        function v = genericNormal(obj, random, frame, sgn)
            %GENERICNORMAL A uniform vector with |<v, v>| / |v|^2 >= GENERIC_NORM_RATIO and the requested sign (0: any).
            for attempt = 1:5000
                v = obj.uniform(random);
                ratio = nuga.validations.SimilitudesAccuracyEvaluator.normRatio(frame, v);
                if sgn ~= 0 && sign(ratio) ~= sgn
                    continue;
                end
                if abs(ratio) >= nuga.validations.SimilitudesAccuracyEvaluator.GENERIC_NORM_RATIO
                    return;
                end
            end
            error('nuga:RuntimeError', 'Could not draw a generic normal.');
        end

        function v = nullDirection(obj, random, frame)
            %NULLDIRECTION a + t*b with <., .> = 0 in DD, rounded to doubles (a positive, b negative generic normal).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            a = nuga.validations.DDMatrix.fromVector(obj.genericNormal(random, frame, +1));
            b = nuga.validations.DDMatrix.fromVector(obj.genericNormal(random, frame, -1));
            m = frame.Metric;
            qa = nuga.validations.OracleCommon.normSq(m, a);
            qb = nuga.validations.OracleCommon.normSq(m, b);
            ab = a.transpose() * (m * b);
            c = ab.A(1, 1);
            t = (-c + sqrt(c * c - qa * qb)) / qb;
            u = a + b.scale(t);
            v = u.toRealVector();
        end

        function v = normal(obj, random, frame, stratum, sgn)
            %NORMAL A normal of the stratum: near-null (stratum 1, indefinite metrics), generic, or widely scaled (2).
            if nargin < 5
                sgn = 0;
            end
            if stratum == 1 && obj.IsIndefinite
                for attempt = 1:500
                    x = obj.nullDirection(random, frame);
                    perturbation = obj.uniform(random);
                    sz = 10.0 ^ (-8.0 + 4.0 * random.nextDouble()) * norm(x) / norm(perturbation);
                    v = x + sz * perturbation;
                    ratio = nuga.validations.SimilitudesAccuracyEvaluator.normRatio(frame, v);
                    if sgn ~= 0 && sign(ratio) ~= sgn
                        continue;
                    end
                    if 1e-9 <= abs(ratio) && abs(ratio) <= 1e-3
                        return;
                    end
                end
            end
            v = obj.genericNormal(random, frame, sgn);
            if stratum == 2
                v = v * nuga.validations.SimilitudesAccuracyEvaluator.wideScale(random, 60.0);
            end
        end

        function out = normalsMatrix(obj, random, frame, stratum, count)
            %NORMALSMATRIX n x count matrix of normals of the stratum.
            out = zeros(obj.Dimensions, count);
            for j = 1:count
                out(:, j) = obj.normal(random, frame, stratum);
            end
        end

        function out = rotorNormals(obj, random, frame, stratum, pairs)
            %ROTORNORMALS 2*pairs normals, both normals of a pair with the same metric sign (a rotor).
            out = zeros(obj.Dimensions, 2 * pairs);
            for p = 1:pairs
                if obj.IsIndefinite
                    if random.next(2) == 0
                        sgn = 1;
                    else
                        sgn = -1;
                    end
                elseif obj.HasPositive
                    sgn = 1;
                else
                    sgn = -1;
                end
                out(:, 2 * p - 1) = obj.normal(random, frame, stratum, sgn);
                out(:, 2 * p) = obj.normal(random, frame, stratum, sgn);
            end
        end

        function s = scale(~, random, stratum, positive)
            %SCALE A scale factor: +-(0.5 + 1.5u), or +-wideScale(20) for stratum 2 (positive: no sign draw).
            if nargin < 4
                positive = false;
            end
            if stratum == 2
                magnitude = nuga.validations.SimilitudesAccuracyEvaluator.wideScale(random, 20.0);
            else
                magnitude = 0.5 + 1.5 * random.nextDouble();
            end
            if positive || random.next(2) == 0
                s = magnitude;
            else
                s = -magnitude;
            end
        end

        function q = subspaceBasis(obj, random, frame, stratum)
            %SUBSPACEBASIS Orthonormal basis of a random grade (n x 0 for grade 0); generic: well-conditioned metric Gram matrix.
            n = obj.Dimensions;
            k = random.next(n + 1);
            if k == 0
                q = zeros(n, 0);
                return;
            end
            metric = frame.Metric.toReal();
            q = zeros(n, k);
            for attempt = 1:1000
                raw = zeros(n, k);
                for j = 1:k
                    raw(:, j) = obj.uniform(random);
                end
                q = nuga.validations.SimilitudesAccuracyEvaluator.orthonormal(raw);
                if stratum ~= 0 || k == n
                    break;
                end
                gram = q.' * (metric * q);
                singular = svd(gram);
                if singular(end) >= nuga.validations.SimilitudesAccuracyEvaluator.GENERIC_GRAM_RATIO
                    break;
                end
            end
            if stratum == 2
                q = q * nuga.validations.SimilitudesAccuracyEvaluator.wideScale(random, 50.0);
            end
        end

        function b = invariantBasis(obj, frame, normalsA)
            %INVARIANTBASIS A proper real eigenspace of the isometry of normalsA (DD oracle), or eye(n).
            n = obj.Dimensions;
            try
                iso = nuga.validations.OracleCommon.versor(frame.Metric, nuga.validations.DDMatrix.fromReal(normalsA), ...
                    nuga.validations.DDMatrix.identity(n));
                truths = nuga.validations.EigenOracle.analyze(iso);
                for k = 1:numel(truths)
                    e = truths{k};
                    if e.IsReal && ~e.Ambiguous && 0 < e.Standard.Columns && e.Standard.Columns < n
                        b = e.Standard.toReal();
                        return;
                    end
                end
            catch
                % Python 'except Exception': fall back to the whole space, which is always invariant
            end
            b = eye(n);
        end

        % ------------------------------------------------------------ invocation helpers

        function v = span(obj, s)
            %SPAN SpanValue of a subspace (the zero blade: grade 0 with weight 0).
            v = nuga.validations.SpanValue(nuga.validations.OracleCommon.basisOf(s, obj.Dimensions), ...
                s.SubspaceDimensions == 0 && double(s.Weight) == 0.0);
        end

        function v = spanList(obj, subspaces)
            %SPANLIST SpanListValue of a cell array of subspaces.
            items = cell(1, numel(subspaces));
            for k = 1:numel(subspaces)
                items{k} = obj.span(subspaces{k});
            end
            v = nuga.validations.SpanListValue(items);
        end

        function v = subspaceList(obj, subspaces)
            %SUBSPACELIST SubspaceListValue of the bases of a cell array of subspaces.
            bases = cell(1, numel(subspaces));
            for k = 1:numel(subspaces)
                bases{k} = nuga.validations.OracleCommon.basisOf(subspaces{k}, obj.Dimensions);
            end
            v = nuga.validations.SubspaceListValue(bases);
        end

        function v = eigenDictionary(obj, dictionary)
            %EIGENDICTIONARY EigenSetValue of an eigenspace struct array (Eigenvalue, Subspace), in its order.
            entries = cell(1, numel(dictionary));
            for k = 1:numel(dictionary)
                entries{k} = nuga.validations.EigenEntry(nuga.validations.DD.fromComplex(complex(dictionary(k).Eigenvalue)), ...
                    nuga.validations.OracleCommon.basisOf(dictionary(k).Subspace, obj.Dimensions), false);
            end
            v = nuga.validations.EigenSetValue(entries);
        end

        function catalog = buildCatalog(obj)
            %BUILDCATALOG The operations (a port of one long C# method; order as in Python).
            n = obj.Dimensions;
            DECISION = nuga.validations.OperationKind.DECISION;
            CONSISTENCY = nuga.validations.OperationKind.CONSISTENCY;
            ops = {};

            % ---- Storage and metadata ----------------------------------------------------------
            ops{end + 1} = op('Storage', 'Stored normals, scale and counts', ...
                {'getReflectionVectorsMatrix', 'getReflectionVector', 'ReflectionVectorsMatrix', 'Count', ...
                'SpaceDimensions', 'ScalingFactor', 'IsProperRotation'}, ...
                @(k, x) nuga.validations.SimilitudesAccuracyEvaluator.storage(simA(k, x)), ...
                @(p) ifA(p, @() nuga.validations.SimilitudesAccuracyEvaluator.storageTruth(p)), CONSISTENCY);
            ops{end + 1} = op('Storage', 'Tolerances and base space', {'Tolerances', 'BaseSpace'}, @tolerancesActual, ...
                @(p) ifA(p, @() nuga.validations.StorageValue([p.Tol.Zero; p.Tol.Geometric; p.Tol.Equivalence; ...
                p.Tol.Rank; double(p.N)])), CONSISTENCY);

            % ---- Maps --------------------------------------------------------------------------
            ops{end + 1} = op('Maps', 'MapVector', {'mapVector'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(simA(k, x).mapVector(x.Vector)), @(p) mapTruth(p, p.Vector));
            ops{end + 1} = op('Maps', 'MapColumnVectors', {'mapColumnVectors'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(simA(k, x).mapColumnVectors(x.Columns)), @(p) mapTruth(p, p.Columns));
            ops{end + 1} = op('Maps', 'GetIsometryMatrix', {'getIsometryMatrix'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(simA(k, x).getIsometryMatrix()), ...
                @(p) ifA(p, @() nuga.validations.MatrixValue(nuga.validations.SimilitudesAccuracyEvaluator.isometryA(p))));
            ops{end + 1} = op('Maps', 'GetSimilarityMatrix', {'getSimilarityMatrix'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(simA(k, x).getSimilarityMatrix()), ...
                @(p) ifA(p, @() similarityTruth(p)));
            ops{end + 1} = op('Maps', 'Matrix forms = maps of the identity (bits)', ...
                {'getSimilarityMatrix', 'getIsometryMatrix'}, @(k, x) matrixForms(k, x, n), ...
                @(p) ifA(p, @() nuga.validations.StorageValue(0.0)), CONSISTENCY);
            ops{end + 1} = op('Maps', 'MapVector (wrong dimension)', {'mapVector'}, ...
                @(k, x) nuga.validations.OracleCommon.vec(simA(k, x).mapVector(zeros(n + 1, 1))), ...
                @(p) nuga.validations.UndefinedValue('vector of the wrong dimension'));

            % ---- Group operations --------------------------------------------------------------
            ops{end + 1} = op('Group', 'Compose', {'compose'}, ...
                @(k, x) simValue(simA(k, x).compose(simB(k, x))), @productTruth);
            ops{end + 1} = op('Group', 'operator *', {'mtimes'}, @(k, x) simValue(simA(k, x) * simB(k, x)), @productTruth);
            ops{end + 1} = op('Group', 'operator /', {'mrdivide'}, @(k, x) simValue(simA(k, x) / simB(k, x)), @quotientTruth);
            ops{end + 1} = op('Group', 'GetInverse', {'getInverse'}, @(k, x) simValue(simA(k, x).getInverse()), @inverseTruth);
            ops{end + 1} = op('Group', 'GetInverse (zero scale)', {'getInverse'}, ...
                @(k, x) simValue(k.Space.similitude(x.NormalsA, 0.0).getInverse()), ...
                @(p) ifA(p, @() nuga.validations.UndefinedValue('zero scale')));
            ops{end + 1} = op('Group', 'WithScalingFactor', {'withScalingFactor'}, ...
                @(k, x) simValue(simA(k, x).withScalingFactor(x.NewScale)), ...
                @(p) ifA(p, @() nuga.validations.SimilitudeValue(p.NormalsA, p.NewScale)));
            ops{end + 1} = op('Group', 'NormalizeReflections', {'normalizeReflections'}, ...
                @(k, x) simValue(simA(k, x).normalizeReflections()), ...
                @(p) ifA(p, @() nuga.validations.SimilitudeValue( ...
                nuga.validations.SimilitudesAccuracyEvaluator.normalizedNormals(p, p.NormalsA), p.ScaleA)));
            ops{end + 1} = op('Group', 'ReflectInHyperplane', {'reflectInHyperplane'}, ...
                @(k, x) simValue(simA(k, x).reflectInHyperplane(x.HyperplaneNormal)), ...
                @(p) reflectTruth(p, p.HyperplaneNormal));
            ops{end + 1} = op('Group', 'ReflectInHyperplane (null normal)', {'reflectInHyperplane'}, ...
                @(k, x) simValue(simA(k, x).reflectInHyperplane(x.NullNormal)), @(p) reflectTruth(p, p.NullNormal));
            ops{end + 1} = op('Group', 'ReflectInSubspace', {'reflectInSubspace'}, ...
                @(k, x) simValue(simA(k, x).reflectInSubspace(bladeOf(k, x.SubspaceBasis, x.SubspaceWeight))), ...
                @reflectSubspaceTruth);
            ops{end + 1} = op('Group', 'MapSimilitude', {'mapSimilitude'}, ...
                @(k, x) simValue(simA(k, x).mapSimilitude(simB(k, x))), @mapSimilitudeTruth);

            % ---- Blades ------------------------------------------------------------------------
            ops{end + 1} = op('Blades', 'MapSubspace', {'mapSubspace'}, ...
                @(k, x) obj.span(simA(k, x).mapSubspace(bladeOf(k, x.SubspaceBasis, x.SubspaceWeight))), ...
                @mapSubspaceTruth);
            ops{end + 1} = op('Blades', 'MapBivector', {'mapBivector'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(simA(k, x).mapBivector( ...
                k.Space.bivectorFromCoefficientsMatrix(x.Bivector)).CoefficientsMatrix), ...
                @(p) ifA(p, @() mapBivectorTruth(p)));
            ops{end + 1} = op('Blades', 'GetReflectionHyperplane', {'getReflectionHyperplane'}, ...
                @(k, x) obj.span(simA(k, x).getReflectionHyperplane(min(x.Index, size(x.NormalsA, 2)))), @hyperplaneTruth);
            ops{end + 1} = op('Blades', 'GetReflectionHyperplanes', {'getReflectionHyperplanes'}, ...
                @(k, x) obj.spanList(simA(k, x).getReflectionHyperplanes()), @(p) ifA(p, @() hyperplanesTruth(p)));
            ops{end + 1} = op('Blades', 'IsInvariantSubspace (random blade)', {'isInvariantSubspace'}, ...
                @(k, x) nuga.validations.OracleCommon.decision(simA(k, x).isInvariantSubspace( ...
                bladeOf(k, x.SubspaceBasis, x.SubspaceWeight))), ...
                @(p) ifA(p, @() nuga.validations.SimilitudesAccuracyEvaluator.invariance(p, p.SubspaceBasis)), DECISION);
            ops{end + 1} = op('Blades', 'IsInvariantSubspace (eigenspace)', {'isInvariantSubspace'}, ...
                @(k, x) nuga.validations.OracleCommon.decision(simA(k, x).isInvariantSubspace( ...
                bladeOf(k, x.InvariantBasis, 1.0))), ...
                @(p) ifA(p, @() nuga.validations.SimilitudesAccuracyEvaluator.invariance(p, p.InvariantBasis)), DECISION);

            % ---- Classification ----------------------------------------------------------------
            ops{end + 1} = op('Classification', 'IsInIdentityComponent', {'isInIdentityComponent'}, ...
                @(k, x) nuga.validations.OracleCommon.decision(nuga.validations.OracleCommon.get(simA(k, x), ...
                'isInIdentityComponent')), ...
                @(p) ifA(p, @() nuga.validations.SimilitudesAccuracyEvaluator.identityComponent(p, p.NormalsA)), DECISION);
            ops{end + 1} = op('Classification', 'IsScaledRotation', {'isScaledRotation'}, ...
                @(k, x) nuga.validations.OracleCommon.decision(nuga.validations.OracleCommon.get(simA(k, x), ...
                'isScaledRotation')), ...
                @(p) ifA(p, @() nuga.validations.SimilitudesAccuracyEvaluator.scaledRotation(p, p.NormalsA, p.ScaleA)), ...
                DECISION);
            ops{end + 1} = op('Classification', 'IsRotation', {'isRotation'}, ...
                @(k, x) nuga.validations.OracleCommon.decision(nuga.validations.OracleCommon.get(simA(k, x), 'isRotation')), ...
                @(p) ifA(p, @() isRotationTruth(p)), DECISION);
            ops{end + 1} = op('Classification', 'HasBivectorLogarithm', {'hasBivectorLogarithm'}, ...
                @(k, x) nuga.validations.OracleCommon.decision(nuga.validations.OracleCommon.get(simA(k, x), ...
                'hasBivectorLogarithm')), @(p) ifA(p, @() hasLogTruth(p)), DECISION);

            % ---- Logarithm ---------------------------------------------------------------------
            % (the isometry and its eigen-analysis are evaluated before the validity test, as Python's arguments)
            ops{end + 1} = op('Logarithm', 'GetLogarithmMatrix (rotor)', {'getLogarithmMatrix'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(simRotor(k, x).getLogarithmMatrix()), ...
                @(p) nuga.validations.SimilitudesAccuracyEvaluator.logarithmTruth(p, p.NormalsRotor, p.ScaleRotor, ...
                nuga.validations.SimilitudesAccuracyEvaluator.isometryRotor(p), ...
                nuga.validations.SimilitudesAccuracyEvaluator.eigenRotor(p), false, ...
                nuga.validations.SimilitudesAccuracyEvaluator.validRotor(p)));
            ops{end + 1} = op('Logarithm', 'GetLogarithmBivector (rotor)', {'getLogarithmBivector'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(simRotor(k, x).getLogarithmBivector().CoefficientsMatrix), ...
                @(p) nuga.validations.SimilitudesAccuracyEvaluator.logarithmTruth(p, p.NormalsRotor, p.ScaleRotor, ...
                nuga.validations.SimilitudesAccuracyEvaluator.isometryRotor(p), ...
                nuga.validations.SimilitudesAccuracyEvaluator.eigenRotor(p), true, ...
                nuga.validations.SimilitudesAccuracyEvaluator.validRotor(p)));
            ops{end + 1} = op('Logarithm', 'GetLogarithmMatrix (arbitrary similitude)', {'getLogarithmMatrix'}, ...
                @(k, x) nuga.validations.OracleCommon.mat(simA(k, x).getLogarithmMatrix()), ...
                @(p) nuga.validations.SimilitudesAccuracyEvaluator.logarithmTruth(p, p.NormalsA, p.ScaleA, ...
                nuga.validations.SimilitudesAccuracyEvaluator.isometryA(p), ...
                nuga.validations.SimilitudesAccuracyEvaluator.eigenA(p), false, ...
                nuga.validations.SimilitudesAccuracyEvaluator.validA(p)));

            % ---- Eigen-analysis ----------------------------------------------------------------
            ops{end + 1} = op('Eigen-analysis', 'GetStandardEigenspaces', {'getStandardEigenspaces'}, ...
                @(k, x) obj.eigenDictionary(simA(k, x).getStandardEigenspaces()), ...
                @(p) ifA(p, @() nuga.validations.SimilitudesAccuracyEvaluator.standardSet( ...
                nuga.validations.SimilitudesAccuracyEvaluator.eigenA(p))));
            ops{end + 1} = op('Eigen-analysis', 'GetGeneralizedEigenspaces', {'getGeneralizedEigenspaces'}, ...
                @(k, x) obj.eigenDictionary(simA(k, x).getGeneralizedEigenspaces()), ...
                @(p) ifA(p, @() nuga.validations.SimilitudesAccuracyEvaluator.generalizedSet( ...
                nuga.validations.SimilitudesAccuracyEvaluator.eigenA(p))));
            ops{end + 1} = op('Eigen-analysis', 'GetInvariantVectorSubspaces', {'getInvariantVectorSubspaces'}, ...
                @(k, x) obj.subspaceList(simA(k, x).getInvariantVectorSubspaces()), ...
                @(p) ifA(p, @() nuga.validations.SimilitudesAccuracyEvaluator.invariantLines( ...
                nuga.validations.SimilitudesAccuracyEvaluator.eigenA(p))));
            ops{end + 1} = op('Eigen-analysis', 'GetInvariantBivectorSubspaces', {'getInvariantBivectorSubspaces'}, ...
                @(k, x) obj.subspaceList(simA(k, x).getInvariantBivectorSubspaces()), ...
                @(p) ifA(p, @() nuga.validations.SimilitudesAccuracyEvaluator.invariantPlanes( ...
                nuga.validations.SimilitudesAccuracyEvaluator.eigenA(p))));
            ops{end + 1} = op('Eigen-analysis', 'GetEigenvectors', {'getEigenvectors'}, ...
                @(k, x) nuga.validations.SimilitudesAccuracyEvaluator.eigenpairs(simA(k, x).getEigenvectors()), ...
                @(p) ifA(p, @() eigenpairTruth(p)));

            catalog = ops;
        end
    end

    % ================================================================ module functions (oracle kernels)
    methods (Static)
        function v = normalsValid(p, normals)
            %NORMALSVALID [valid, ambiguous]: the library's test |<u,u>|/|u|^2 > Zero*mu; ambiguous within a factor 100 of it.
            %   Python returns the tuple (valid, ambiguous); here a 1 x 2 logical row.
            threshold = p.Tol.Zero * p.Mu;
            valid = true;
            ambiguous = false;
            [ratios, zeroNorm] = nuga.validations.SimilitudesAccuracyEvaluator.columnNormRatios(p.M, normals);
            for j = 1:numel(ratios)
                if zeroNorm(j)
                    valid = false;
                    continue;
                end
                ratio = abs(ratios(j));
                if ~(ratio > threshold)
                    valid = false;
                end
                if 1e-2 * threshold <= ratio && ratio <= 1e2 * threshold
                    ambiguous = true;
                end
            end
            v = [valid, ambiguous];
        end

        function v = invalidNormals(validity)
            %INVALIDNORMALS UndefinedValue('a normal is zero, null or light-like', ambiguous = validity(2)).
            v = nuga.validations.UndefinedValue('a normal is zero, null or light-like', validity(2));
        end

        function v = identityComponent(p, normals)
            %IDENTITYCOMPONENT Decision: an even number of reflections with an even number of negative norms (margin: min |ratio|).
            if mod(normals.Columns, 2) ~= 0
                v = nuga.validations.DecisionValue(false, Inf, 0.0);
                return;
            end
            negatives = 0;
            margin = Inf;
            ratios = nuga.validations.SimilitudesAccuracyEvaluator.columnNormRatios(p.M, normals);
            for j = 1:numel(ratios)
                ratio = ratios(j);
                if ratio < 0.0
                    negatives = negatives + 1;
                end
                margin = min(margin, abs(ratio));
            end
            v = nuga.validations.DecisionValue(mod(negatives, 2) == 0, margin, 0.0);
        end

        function v = scaledRotation(p, normals, scale)
            %SCALEDROTATION identityComponent for a positive scale, otherwise a firm false.
            if nuga.validations.DD.toDouble(scale) > 0.0
                v = nuga.validations.SimilitudesAccuracyEvaluator.identityComponent(p, normals);
            else
                v = nuga.validations.DecisionValue(false, Inf, 0.0);
            end
        end

        function [exists, ambiguous] = realLogarithmExists(eigen)
            %REALLOGARITHMEXISTS Culver's test on the negative eigenvalues (cell of EigenTruth): [exists, ambiguous].
            exists = true;
            ambiguous = false;
            for k = 1:numel(eigen)
                e = eigen{k};
                if double(real(e.Lam)) >= 0.0
                    continue;
                end
                if e.Ambiguous
                    ambiguous = true;
                    continue;
                end
                if e.IsReal
                    if e.Algebraic ~= e.Geometric
                        ambiguous = true;
                    elseif mod(e.Algebraic, 2) ~= 0
                        exists = false;
                    end
                elseif abs(double(imag(e.Lam))) <= 1e-8 * double(abs(e.Lam))
                    ambiguous = true;
                end
            end
        end

        function v = logarithmTruth(p, normals, scale, rotor, eigen, coefficients, validity)
            %LOGARITHMTRUTH LogarithmValue of the rotor (principal logarithm when no eigenvalue is real negative).
            %   coefficients: the truth of GetLogarithmBivector (logarithm times M^-1, compared
            %   through the generator actual*M).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if ~validity(1)
                v = nuga.validations.SimilitudesAccuracyEvaluator.invalidNormals(validity);
                return;
            end
            sr = nuga.validations.SimilitudesAccuracyEvaluator.scaledRotation(p, normals, scale);
            if ~sr.Value
                v = nuga.validations.UndefinedValue('not a scaled rotation');
                return;
            end
            [exists, ambiguous] = nuga.validations.SimilitudesAccuracyEvaluator.realLogarithmExists(eigen);
            if ~exists
                v = nuga.validations.UndefinedValue('no real logarithm (Culver)', ambiguous);
                return;
            end
            target = [];
            negativeReal = false;
            for k = 1:numel(eigen)
                if eigen{k}.IsReal && double(real(eigen{k}.Lam)) < 0.0
                    negativeReal = true;
                    break;
                end
            end
            if ~negativeReal
                lg = nuga.validations.SimilitudesAccuracyEvaluator.principalLogOrEmpty(rotor);
                if isempty(lg)
                    v = nuga.validations.UndefinedValue('oracle limitation: reference logm did not converge', true);
                    return;
                end
                if coefficients
                    target = lg * p.Frame.MetricInverse;
                else
                    target = lg;
                end
            end
            if coefficients
                toGenerator = p.M;
            else
                toGenerator = [];
            end
            v = nuga.validations.LogarithmValue(rotor, target, toGenerator);
            v.withDomainAmbiguous(ambiguous || validity(2));
        end

        function lg = principalLogOrEmpty(rotor)
            %PRINCIPALLOGOREMPTY Principal logarithm, retried once with 30 more digits; [] when both fail.
            %   Rotors of nearly null normals can defeat logm at the working precision.
            lg = [];
            for extraDigits = [0, 30]
                try
                    candidate = nuga.validations.DDMatrix.principalLog(rotor, extraDigits);
                    if all(isfinite(candidate.toReal()), 'all')
                        lg = candidate;
                        return;
                    end
                catch
                    % try again with more digits
                end
            end
        end

        function v = invariance(p, basis)
            %INVARIANCE Decision |V*Q - Q*Q'*V*Q|_F / |V*Q|_F <= Geometric for an orthonormal basis Q of the span.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            q = basis.orthonormalize();
            if q.Columns == 0 || q.Columns == p.N
                v = nuga.validations.DecisionValue(true, 0.0, p.Tol.Geometric);
                return;
            end
            image = nuga.validations.SimilitudesAccuracyEvaluator.isometryA(p) * q;
            coefficients = q.transpose() * image;
            rejection = image - q * coefficients;
            rho = rejection.Norm / image.Norm;
            v = nuga.validations.DecisionValue(rho <= p.Tol.Geometric, rho, p.Tol.Geometric);
        end

        function v = hyperplane(p, normal)
            %HYPERPLANE SpanValue of the mirror {x : <x, normal>_M = 0} (the complement of M*normal).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            covector = p.M * normal;
            c = covector.append(nuga.validations.DDMatrix.identity(p.N));
            q = c.orthonormalize();
            v = nuga.validations.SpanValue(q.subColumns(2, q.Columns - 1), false);
        end

        function out = normalizedNormals(p, normals)
            %NORMALIZEDNORMALS Every normal divided by sqrt(|<n, n>_M|).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            out = nuga.validations.DDMatrix(normals.Rows, normals.Columns);
            for j = 1:normals.Columns
                n = normals.column(j);
                factor = nuga.validations.DD.ONE / sqrt(abs(nuga.validations.OracleCommon.normSq(p.M, n)));
                scaled = n.scale(factor);
                out = out.setColumn(j, scaled);
            end
        end

        function r = reverseColumns(m)
            %REVERSECOLUMNS The columns in reverse order.
            if m.Columns == 0
                r = m;
                return;
            end
            r = nuga.validations.DDMatrix.wrap(m.A(:, end:-1:1), m.Rows, m.Columns);
        end

        function r = appendInternal(a, b)
            %APPENDINTERNAL Columns of a followed by the columns of b (Python append; append is a MATLAB builtin).
            if a.Columns == 0
                r = b;
                return;
            end
            if b.Columns == 0
                r = a;
                return;
            end
            r = a.append(b);
        end

        function out = markUnresolved(eigen, matrix)
            %MARKUNRESOLVED Copies of the EigenTruth entries marked ambiguous when 100*eps*|A|_F exceeds the match tolerance.
            nrm = matrix.Norm;
            epsilon = nuga.validations.AccuracyEvaluatorBase.EPS;
            tol = nuga.validations.EigenSetValue.MATCH_TOLERANCE;
            out = eigen;
            for k = 1:numel(eigen)
                e = eigen{k};
                if 100.0 * epsilon * nrm > tol * max(1.0, nuga.validations.DD.absDouble(e.Lam)) && ~e.Ambiguous
                    out{k} = nuga.validations.EigenTruth(e.Lam, e.IsReal, e.Algebraic, e.Geometric, e.Standard, ...
                        e.Generalized, true);
                end
            end
        end

        function v = standardSet(eigen)
            %STANDARDSET EigenSetValue of the standard eigenspaces.
            entries = cell(1, numel(eigen));
            for k = 1:numel(eigen)
                entries{k} = nuga.validations.EigenEntry(eigen{k}.Lam, eigen{k}.Standard, eigen{k}.Ambiguous);
            end
            v = nuga.validations.EigenSetValue(entries);
        end

        function v = generalizedSet(eigen)
            %GENERALIZEDSET EigenSetValue of the generalized eigenspaces.
            entries = cell(1, numel(eigen));
            for k = 1:numel(eigen)
                entries{k} = nuga.validations.EigenEntry(eigen{k}.Lam, eigen{k}.Generalized, eigen{k}.Ambiguous);
            end
            v = nuga.validations.EigenSetValue(entries);
        end

        function v = invariantLines(eigen)
            %INVARIANTLINES InvariantListValue of grade 1 over the real eigenspaces.
            [spaces, count, anyAmbiguous] = nuga.validations.SimilitudesAccuracyEvaluator.invariantSpaces(eigen, true);
            v = nuga.validations.InvariantListValue(nuga.validations.SimilitudesAccuracyEvaluator.standardSet(eigen), ...
                spaces, 1, count, anyAmbiguous);
        end

        function v = invariantPlanes(eigen)
            %INVARIANTPLANES InvariantListValue of grade 2 over the complex eigenspaces.
            [spaces, count, anyAmbiguous] = nuga.validations.SimilitudesAccuracyEvaluator.invariantSpaces(eigen, false);
            v = nuga.validations.InvariantListValue(nuga.validations.SimilitudesAccuracyEvaluator.standardSet(eigen), ...
                spaces, 2, count, anyAmbiguous);
        end

        % Cached derived quantities of a problem record.

        function m = isometryA(p)
            %ISOMETRYA The isometry of NormalsA (cached).
            m = p.cached('isometry_a', @() nuga.validations.OracleCommon.versor(p.M, p.NormalsA, ...
                nuga.validations.DDMatrix.identity(p.N)));
        end

        function m = isometryRotor(p)
            %ISOMETRYROTOR The isometry of NormalsRotor (cached).
            m = p.cached('isometry_rotor', @() nuga.validations.OracleCommon.versor(p.M, p.NormalsRotor, ...
                nuga.validations.DDMatrix.identity(p.N)));
        end

        function e = eigenA(p)
            %EIGENA EigenOracle analysis of isometryA, unresolved entries marked (cached).
            e = p.cached('eigen_a', @() nuga.validations.SimilitudesAccuracyEvaluator.markUnresolved( ...
                nuga.validations.EigenOracle.analyze(nuga.validations.SimilitudesAccuracyEvaluator.isometryA(p)), ...
                nuga.validations.SimilitudesAccuracyEvaluator.isometryA(p)));
        end

        function e = eigenRotor(p)
            %EIGENROTOR EigenOracle analysis of isometryRotor, unresolved entries marked (cached).
            e = p.cached('eigen_rotor', @() nuga.validations.SimilitudesAccuracyEvaluator.markUnresolved( ...
                nuga.validations.EigenOracle.analyze(nuga.validations.SimilitudesAccuracyEvaluator.isometryRotor(p)), ...
                nuga.validations.SimilitudesAccuracyEvaluator.isometryRotor(p)));
        end

        function v = validA(p)
            %VALIDA normalsValid of NormalsA (cached).
            v = p.cached('valid_a', @() nuga.validations.SimilitudesAccuracyEvaluator.normalsValid(p, p.NormalsA));
        end

        function v = validB(p)
            %VALIDB normalsValid of NormalsB (cached).
            v = p.cached('valid_b', @() nuga.validations.SimilitudesAccuracyEvaluator.normalsValid(p, p.NormalsB));
        end

        function v = validRotor(p)
            %VALIDROTOR normalsValid of NormalsRotor (cached).
            v = p.cached('valid_rotor', @() nuga.validations.SimilitudesAccuracyEvaluator.normalsValid(p, p.NormalsRotor));
        end
    end

    methods (Static, Hidden)
        function count = bitMismatches(a, b)
            %BITMISMATCHES Number of entries whose IEEE bit patterns differ (numel(a) + 1 for another shape).
            a = double(a);
            b = double(b);
            if ~isequal(size(a), size(b))
                count = numel(a) + 1;
                return;
            end
            if isempty(a)
                count = 0;
                return;
            end
            count = double(sum(typecast(a(:), 'int64') ~= typecast(b(:), 'int64')));
        end

        function result = orthonormal(columns)
            %ORTHONORMAL Two-pass classical Gram-Schmidt in doubles (C# Orthonormal).
            result = double(columns);
            for j = 1:size(result, 2)
                v = result(:, j);
                for pass = 1:2
                    for i = 1:j - 1
                        q = result(:, i);
                        v = v - (q.' * v) * q;
                    end
                end
                result(:, j) = v / norm(v);
            end
        end

        function s = wideScale(random, maxExponent)
            %WIDESCALE 10^(-6 + (maxExponent + 6)*u).
            s = 10.0 ^ (-6.0 + (maxExponent + 6.0) * random.nextDouble());
        end

        function r = normRatio(frame, vector)
            %NORMRATIO <v, v>_M / |v|^2 of a double vector in DD, as a double (0 for v = 0).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            v = nuga.validations.DDMatrix.fromVector(vector);
            q = nuga.validations.OracleCommon.normSq(frame.Metric, v);
            ee = v.transpose() * v;
            e = ee.A(1, 1);
            if logical(e == 0)
                r = 0.0;
            else
                r = nuga.validations.DD.toDouble(q / e);
            end
        end

        function [ratios, zeroNorm] = columnNormRatios(metric, normals)
            %COLUMNNORMRATIOS float(<n, n>_M / (n'*n)) of every column (NaN where n = 0) and the zero-norm flags.
            %   The column loop of Python's normals_valid / identity_component, evaluated on the
            %   whole matrix (each symbolic call costs about a millisecond).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            k = normals.Columns;
            ratios = zeros(1, k);
            zeroNorm = false(1, k);
            if k == 0
                return;
            end
            mn = metric * normals;
            q = sum(normals.A .* mn.A, 1);
            e = sum(normals.A .^ 2, 1);
            for j = 1:k
                zeroNorm(j) = logical(e(j) == 0);
                if zeroNorm(j)
                    ratios(j) = NaN;
                else
                    ratios(j) = nuga.validations.DD.toDouble(q(j) / e(j));
                end
            end
        end

        function [spaces, count, anyAmbiguous] = invariantSpaces(eigen, wantReal)
            %INVARIANTSPACES Standard bases of the real (wantReal) or complex eigenvalues, their geometric multiplicity sum and any ambiguity.
            spaces = {};
            count = 0;
            anyAmbiguous = false;
            for k = 1:numel(eigen)
                e = eigen{k};
                anyAmbiguous = anyAmbiguous || e.Ambiguous;
                if e.IsReal == wantReal
                    spaces{end + 1} = e.Standard; %#ok<AGROW>
                    count = count + e.Geometric;
                end
            end
        end

        % ------------------------------------------------------------ invocation helpers

        function s = a(k, x)
            %A The contestant's similitude of NormalsA and ScaleA.
            s = k.Space.similitude(x.NormalsA, x.ScaleA);
        end

        function s = b(k, x)
            %B The contestant's similitude of NormalsB and ScaleB.
            s = k.Space.similitude(x.NormalsB, x.ScaleB);
        end

        function s = rotor(k, x)
            %ROTOR The contestant's similitude of NormalsRotor and ScaleRotor.
            s = k.Space.similitude(x.NormalsRotor, x.ScaleRotor);
        end

        function s = blade(k, basis, weight)
            %BLADE The contestant's scalar (empty basis) or subspace of basis and weight.
            if size(basis, 2) == 0
                s = k.Space.scalar(weight);
            else
                s = k.Space.subspace(basis, weight, false);
            end
        end

        function v = simInternal(s)
            %SIMINTERNAL SimilitudeValue of a contestant's similitude (Python _sim).
            v = nuga.validations.SimilitudeValue(nuga.validations.DDMatrix.fromReal(double(s.getReflectionVectorsMatrix())), ...
                nuga.validations.DD.dd(double(nuga.validations.OracleCommon.get(s, 'ScalingFactor'))));
        end

        function v = eigenpairs(pairs)
            %EIGENPAIRS EigenpairListValue of a getEigenvectors struct array (eigenvalues with |Im| <= 1e-8 made real).
            out = struct('Mu', {}, 'Vector', {});
            for k = 1:numel(pairs)
                z = complex(double(pairs(k).Eigenvalue));
                if abs(imag(z)) <= 1e-8 * max(1.0, abs(z))
                    lam = complex(real(z), 0.0);
                else
                    lam = z;
                end
                out(end + 1) = nuga.validations.EigenpairListValue.pair(nuga.validations.DD.fromComplex(lam), ...
                    nuga.validations.DDMatrix.fromVector(real(double(pairs(k).Eigenvector)))); %#ok<AGROW>
            end
            v = nuga.validations.EigenpairListValue(out);
        end

        function v = storage(s)
            %STORAGE The stored normals (matrix, by index, as s[j] and by iteration), scale, counts and parity.
            normals = double(s.getReflectionVectorsMatrix());
            count = double(nuga.validations.OracleCommon.get(s, 'Count'));
            data = normals(:);
            for j = 1:count
                data = [data; double(s.getReflectionVector(j))]; %#ok<AGROW>
            end
            for j = 1:count
                data = [data; s.ReflectionVectorsMatrix(:, j)]; %#ok<AGROW>   Python s[j]
            end
            for j = 1:count
                data = [data; s.ReflectionVectorsMatrix(:, j)]; %#ok<AGROW>   Python iter(s)
            end
            data = [data; double(nuga.validations.OracleCommon.get(s, 'ScalingFactor')); count; ...
                double(nuga.validations.OracleCommon.get(s, 'SpaceDimensions')); ...
                double(logical(nuga.validations.OracleCommon.get(s, 'IsProperRotation')))];
            v = nuga.validations.StorageValue(data);
        end

        function v = storageTruth(p)
            %STORAGETRUTH The storage expected from NormalsA and ScaleA.
            normals = p.NormalsA;
            columnMajor = normals.toColumnMajorArray();
            data = [columnMajor; columnMajor; columnMajor; columnMajor; nuga.validations.DD.toDouble(p.ScaleA); ...
                normals.Columns; p.N; double(mod(normals.Columns, 2) == 0)];
            v = nuga.validations.StorageValue(data);
        end
    end
end

% =================================================================== local helpers (catalog)
% Names must not shadow operator functions or builtins (le, plus, append, sim, ...): local functions take precedence.

function o = op(group, name, covers, invoke, oracle, kind)
    %OP One entry of the operation catalog.
if nargin < 6
    kind = nuga.validations.OperationKind.VALUE;
end
o = nuga.validations.Operation(name, group, covers, invoke, oracle, kind);
end

function s = simA(k, x)
    %SIMA Library similitude A.
s = nuga.validations.SimilitudesAccuracyEvaluator.a(k, x);
end

function s = simB(k, x)
    %SIMB Library similitude B.
s = nuga.validations.SimilitudesAccuracyEvaluator.b(k, x);
end

function s = simRotor(k, x)
    %SIMROTOR Library similitude of the test rotor.
s = nuga.validations.SimilitudesAccuracyEvaluator.rotor(k, x);
end

function s = bladeOf(k, basis, weight)
    %BLADEOF Library blade of a basis and a weight.
s = nuga.validations.SimilitudesAccuracyEvaluator.blade(k, basis, weight);
end

function v = simValue(s)
    %SIMVALUE Value of a library similitude (map and scale).
v = nuga.validations.SimilitudesAccuracyEvaluator.simInternal(s);
end

function v = ifA(p, factory)
% factory() when NormalsA is valid, otherwise the undefined value of the invalid normals.
va = nuga.validations.SimilitudesAccuracyEvaluator.validA(p);
if va(1)
    v = factory();
else
    v = nuga.validations.SimilitudesAccuracyEvaluator.invalidNormals(va);
end
end

function v = ifAB(p, factory)
% factory() when NormalsA and NormalsB are valid.
va = nuga.validations.SimilitudesAccuracyEvaluator.validA(p);
vb = nuga.validations.SimilitudesAccuracyEvaluator.validB(p);
if ~va(1)
    v = nuga.validations.SimilitudesAccuracyEvaluator.invalidNormals(va);
    return;
end
if ~vb(1)
    v = nuga.validations.SimilitudesAccuracyEvaluator.invalidNormals(vb);
    return;
end
v = factory();
end

function v = tolerancesActual(k, x)
    %TOLERANCESACTUAL Tolerances and dimension of the base space.
s = simA(k, x);
t = s.Tolerances;
v = nuga.validations.StorageValue([t.Zero; t.Geometric; t.Equivalence; t.Rank; double(s.BaseSpace.Dimensions)]);
end

function v = mapTruth(p, x)
    %MAPTRUTH Reference value of MapVector, MapColumnVectors.
v = ifA(p, @() mapValue(p, x));
end

function v = mapValue(p, x)
    %MAPVALUE Reference value of the similitude A applied to x.
mapped = nuga.validations.OracleCommon.versor(p.M, p.NormalsA, x);
v = nuga.validations.MatrixValue(mapped.scale(p.ScaleA));
end

function v = similarityTruth(p)
    %SIMILARITYTRUTH Reference value of GetSimilarityMatrix.
iso = nuga.validations.SimilitudesAccuracyEvaluator.isometryA(p);
v = nuga.validations.MatrixValue(iso.scale(p.ScaleA));
end

function v = matrixForms(k, x, n)
    %MATRIXFORMS Counts bits that differ between the matrix forms and the maps of the identity.
s = simA(k, x);
identity = eye(n);
unscaled = s.withScalingFactor(1.0);
mismatches = nuga.validations.SimilitudesAccuracyEvaluator.bitMismatches(s.getSimilarityMatrix(), ...
    s.mapColumnVectors(identity)) + nuga.validations.SimilitudesAccuracyEvaluator.bitMismatches( ...
    s.getIsometryMatrix(), unscaled.mapColumnVectors(identity));
v = nuga.validations.StorageValue(double(mismatches));
end

function v = productTruth(p)
    %PRODUCTTRUTH Reference value of Compose, operator *.
v = ifAB(p, @() nuga.validations.SimilitudeValue(nuga.validations.SimilitudesAccuracyEvaluator.appendInternal( ...
    p.NormalsA, p.NormalsB), p.ScaleA * p.ScaleB));
end

function v = quotientTruth(p)
% Python: p.scale_b == 0 and valid_a(p)[0] and valid_b(p)[0] (short-circuit)
if logical(p.ScaleB == 0)
    va = nuga.validations.SimilitudesAccuracyEvaluator.validA(p);
    if va(1)
        vb = nuga.validations.SimilitudesAccuracyEvaluator.validB(p);
        if vb(1)
            v = nuga.validations.UndefinedValue('zero scale');
            return;
        end
    end
end
v = ifAB(p, @() nuga.validations.SimilitudeValue(nuga.validations.SimilitudesAccuracyEvaluator.appendInternal( ...
    p.NormalsA, nuga.validations.SimilitudesAccuracyEvaluator.reverseColumns(p.NormalsB)), p.ScaleA / p.ScaleB));
end

function v = inverseTruth(p)
    %INVERSETRUTH Reference value of GetInverse.
va = nuga.validations.SimilitudesAccuracyEvaluator.validA(p);
if va(1) && logical(p.ScaleA == 0)
    v = nuga.validations.UndefinedValue('zero scale');
    return;
end
v = ifA(p, @() nuga.validations.SimilitudeValue(nuga.validations.SimilitudesAccuracyEvaluator.reverseColumns( ...
    p.NormalsA), nuga.validations.DD.ONE / p.ScaleA));
end

function v = reflectTruth(p, normal)
    %REFLECTTRUTH Reference value of ReflectInHyperplane, ReflectInHyperplane (null normal).
if isempty(normal)
    v = [];
    return;
end
va = nuga.validations.SimilitudesAccuracyEvaluator.validA(p);
if ~va(1)
    v = nuga.validations.SimilitudesAccuracyEvaluator.invalidNormals(va);
    return;
end
validity = nuga.validations.SimilitudesAccuracyEvaluator.normalsValid(p, normal);
if ~validity(1)
    v = nuga.validations.SimilitudesAccuracyEvaluator.invalidNormals(validity);
    return;
end
v = nuga.validations.SimilitudeValue(nuga.validations.OracleCommon.reflect(p.M, normal, p.NormalsA), p.ScaleA);
v.withDomainAmbiguous(validity(2));
end

function v = reflectSubspaceTruth(p)
    %REFLECTSUBSPACETRUTH Reference value of ReflectInSubspace.
va = nuga.validations.SimilitudesAccuracyEvaluator.validA(p);
if ~va(1)
    v = nuga.validations.SimilitudesAccuracyEvaluator.invalidNormals(va);
    return;
end
basis = p.SubspaceBasis;
k = basis.Columns;
if k == 0 || k == p.N
    v = nuga.validations.SimilitudeValue(p.NormalsA, p.ScaleA);
    return;
end
mb = p.M * basis;
gram = basis.transpose() * mb;
singular = svd(gram.toReal());
if singular(1) > 0.0
    ratio = singular(end) / singular(1);
else
    ratio = 0.0;
end
ambiguous = 1e-2 * p.Tol.Zero <= ratio && ratio <= 1e2 * p.Tol.Zero;
if ~(ratio > p.Tol.Zero)
    v = nuga.validations.UndefinedValue('null (degenerate) subspace', ambiguous);
    return;
end
btm = basis.transpose() * p.M;
projector = basis * gram.solve(btm);
projected = projector * p.NormalsA;
reflected = projected.scale(nuga.validations.DD.dd(2.0)) - p.NormalsA;
v = nuga.validations.SimilitudeValue(reflected, p.ScaleA);
v.withDomainAmbiguous(ambiguous);
end

function v = mapSimilitudeTruth(p)
    %MAPSIMILITUDETRUTH Reference value of MapSimilitude.
va = nuga.validations.SimilitudesAccuracyEvaluator.validA(p);
vb = nuga.validations.SimilitudesAccuracyEvaluator.validB(p);
if va(1) && vb(1) && logical(p.ScaleA == 0)
    v = nuga.validations.UndefinedValue('zero scale');
    return;
end
v = ifAB(p, @() nuga.validations.SimilitudeValue(nuga.validations.OracleCommon.versor(p.M, p.NormalsA, p.NormalsB), ...
    p.ScaleB));
end

function v = mapSubspaceTruth(p)
    %MAPSUBSPACETRUTH Reference value of MapSubspace.
va = nuga.validations.SimilitudesAccuracyEvaluator.validA(p);
if ~va(1)
    v = nuga.validations.SimilitudesAccuracyEvaluator.invalidNormals(va);
    return;
end
basis = p.SubspaceBasis;
if basis.Columns > 0 && logical(p.ScaleA == 0)
    v = nuga.validations.SpanValue(nuga.validations.DDMatrix(p.N, 0), true);
    return;
end
v = nuga.validations.SpanValue(nuga.validations.OracleCommon.versor(p.M, p.NormalsA, basis), false);
end

function v = mapBivectorTruth(p)
    %MAPBIVECTORTRUTH Reference value of MapBivector.
iso = nuga.validations.SimilitudesAccuracyEvaluator.isometryA(p);
mapped = iso * p.Bivector * iso.transpose();
v = nuga.validations.MatrixValue(mapped.scale(p.ScaleA * p.ScaleA));
end

function v = hyperplaneTruth(p)
    %HYPERPLANETRUTH Reference value of GetReflectionHyperplane.
if p.NormalsA.Columns == 0
    v = [];
    return;
end
v = ifA(p, @() nuga.validations.SimilitudesAccuracyEvaluator.hyperplane(p, ...
    p.NormalsA.column(min(p.Index, p.NormalsA.Columns))));
end

function v = hyperplanesTruth(p)
    %HYPERPLANESTRUTH Reference value of GetReflectionHyperplanes.
items = cell(1, p.NormalsA.Columns);
for j = 1:p.NormalsA.Columns
    items{j} = nuga.validations.SimilitudesAccuracyEvaluator.hyperplane(p, p.NormalsA.column(j));
end
v = nuga.validations.SpanListValue(items);
end

function v = isRotationTruth(p)
    %ISROTATIONTRUTH Reference value of IsRotation.
sr = nuga.validations.SimilitudesAccuracyEvaluator.scaledRotation(p, p.NormalsA, p.ScaleA);
distance = abs(nuga.validations.DD.toDouble(p.ScaleA - nuga.validations.DD.ONE));
nearOne = distance <= p.Tol.Zero;
if ~nearOne && ~sr.Value
    v = nuga.validations.DecisionValue(false, Inf, 0.0);
elseif ~nearOne
    v = nuga.validations.DecisionValue(false, distance, p.Tol.Zero);
elseif ~sr.Value
    v = sr;
else
    v = nuga.validations.DecisionValue(true, distance, p.Tol.Zero);
end
end

function v = hasLogTruth(p)
    %HASLOGTRUTH Reference value of HasBivectorLogarithm.
sr = nuga.validations.SimilitudesAccuracyEvaluator.scaledRotation(p, p.NormalsA, p.ScaleA);
if ~sr.Value
    v = sr;
    return;
end
[exists, ambiguous] = nuga.validations.SimilitudesAccuracyEvaluator.realLogarithmExists( ...
    nuga.validations.SimilitudesAccuracyEvaluator.eigenA(p));
v = nuga.validations.DecisionValue(exists, sr.Quantity, sr.Threshold, ambiguous);
end

function v = eigenpairTruth(p)
    %EIGENPAIRTRUTH Reference value of GetEigenvectors.
eigen = nuga.validations.SimilitudesAccuracyEvaluator.eigenA(p);
v = nuga.validations.EigenpairTruthValue(nuga.validations.SimilitudesAccuracyEvaluator.isometryA(p), ...
    nuga.validations.SimilitudesAccuracyEvaluator.standardSet(eigen), eigen);
end
