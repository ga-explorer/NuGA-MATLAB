function bad = runValidations(name, varargin)
%RUNVALIDATIONS Command-line entry point of the validations (port of python -m nuga.validations).
%   bad = nuga.validations.runValidations(name, 'Trials', 1000, 'Seed', 42, 'Min', 2, 'Max', 8,
%   'AllLines', false) runs one evaluator or suite and returns the number of failures; the
%   Python CLI exits with status 1 when bad > 0. runValidations() with no argument lists the names.
%
%   Per-family evaluators (the C# *AccuracyEvaluator over the C# test-space list, for every
%   dimension in [Min, Max]; a result line fails when its maximum error exceeds the display
%   tolerance 1e-7):
%     grassmann, euclidean-{space,subspace,bivector,similitude},
%     {canonical,sylvester,witt}-{space,subspace,bivector,similitude}, and 'all' (every one of them).
%   Each dimension prints '<name> n=<n>: <lines> result lines, <failures> above tolerance';
%   'AllLines' also prints every result line.
%
%   Suites (each prints '<name>: <bad> unexpected failures'):
%     pseudo-euclidean (BCH rows excluded), witt-robustness, rotor-tracer, witt-converter,
%     euclidean-validations, quadratic-space-validations, witt-metric-quadratic,
%     euclidean-metric-quadratic, {spaces,subspaces,bivectors,similitudes}-oracle (Symbolic Math
%     Toolbox), cross-{spaces,subspaces,bivectors,similitudes}-{witt,euclidean},
%     cga-geometric-space-validations, canonical-cga-validations (Min/Max are Euclidean
%     dimensions; runs CGA dimensions max(4, Min + 2) .. min(14, Max + 2)), canonical-cga-accuracy,
%     witt-cga-accuracy, cga-comparison.
%
%   Example:
%     nuga.validations.runValidations('witt-space', 'Trials', 100, 'Min', 2, 'Max', 6)
%     nuga.validations.runValidations('pseudo-euclidean', 'Trials', 1000, 'Min', 4, 'Max', 4)

V = 'nuga.validations.';
evaluators = evaluatorTable();
suites = suiteNames();
if nargin < 1 || isempty(name)
    fprintf('Evaluators: %s, all\n', strjoin(evaluators(:, 1).', ', '));
    fprintf('Suites: %s\n', strjoin(suites, ', '));
    bad = 0;
    return;
end
p = inputParser;
p.addParameter('Trials', 1000);
p.addParameter('Seed', 42);
p.addParameter('Min', 2);
p.addParameter('Max', 8);
p.addParameter('AllLines', false);
p.parse(varargin{:});
a = p.Results;
name = char(name);
warnState = warning('off', 'all');            % Python: warnings.filterwarnings("ignore", RuntimeWarning)
restoreWarnings = onCleanup(@() warning(warnState));

if any(strcmp(name, suites))
    bad = runSuite(name, a, V);
    return;
end
if strcmp(name, 'all')
    names = evaluators(:, 1).';
elseif any(strcmp(name, evaluators(:, 1)))
    names = {name};
else
    error('nuga:ValueError', 'Unknown evaluator or suite "%s"; call runValidations() for the list.', name);
end
totalFailures = 0;
for i = 1:numel(names)
    row = evaluators(strcmp(evaluators(:, 1), names{i}), :);
    for n = a.Min:a.Max
        lines = 0;
        failures = 0;
        list = evaluatorsFor(row, n, a.Trials, a.Seed, ~a.AllLines, V);
        for k = 1:numel(list)
            e = list{k};
            results = e.runFullBenchmark();
            lines = lines + numel(results);
            failures = failures + numel(e.failures());
            if a.AllLines
                for j = 1:numel(results)
                    r = results{j};
                    if r.Passed, flag = 'PASS'; else, flag = 'FAIL'; end
                    fprintf('%s n=%2d %s max=%10.3e  %s  [%s]\n', names{i}, n, flag, r.MaxError, r.Name, r.Note);
                end
            end
        end
        totalFailures = totalFailures + failures;
        fprintf('%s n=%d: %d result lines, %d above tolerance\n', names{i}, n, lines, failures);
    end
end
bad = totalFailures;
end

% ====================================================================== evaluators

function t = evaluatorTable()
%EVALUATORTABLE name, class, space-list kind (validations/__main__.py EVALUATORS).
t = {
    'grassmann',            'GrassmannSpaceAccuracyEvaluator',      'dim'
    'euclidean-space',      'EuclideanSpaceAccuracyEvaluator',      'dim'
    'euclidean-subspace',   'EuclideanSubspaceAccuracyEvaluator',   'dim'
    'euclidean-bivector',   'EuclideanBivectorAccuracyEvaluator',   'dim'
    'euclidean-similitude', 'EuclideanSimilitudeAccuracyEvaluator', 'dim'
    'canonical-space',      'CanonicalSpaceAccuracyEvaluator',      'canonical'
    'canonical-subspace',   'CanonicalSubspaceAccuracyEvaluator',   'canonical'
    'canonical-bivector',   'CanonicalBivectorAccuracyEvaluator',   'canonical'
    'canonical-similitude', 'CanonicalSimilitudeAccuracyEvaluator', 'canonical'
    'sylvester-space',      'SylvesterSpaceAccuracyEvaluator',      'sylvester'
    'sylvester-subspace',   'SylvesterSubspaceAccuracyEvaluator',   'sylvester'
    'sylvester-bivector',   'SylvesterBivectorAccuracyEvaluator',   'sylvester'
    'sylvester-similitude', 'SylvesterSimilitudeAccuracyEvaluator', 'sylvester'
    'witt-space',           'WittSpaceAccuracyEvaluator',           'witt'
    'witt-subspace',        'WittSubspaceAccuracyEvaluator',        'witt'
    'witt-bivector',        'WittBivectorAccuracyEvaluator',        'witt'
    'witt-similitude',      'WittSimilitudeAccuracyEvaluator',      'witt'
    };
end

function list = evaluatorsFor(row, n, trials, seed, verbose, V)
%EVALUATORSFOR The evaluator instances the C# RunFullBenchmarks(new[] { n }, ...) would create.
cls = [V row{2}];
switch row{3}
    case 'dim'
        list = {feval(cls, n, trials, seed, verbose)};
    case 'canonical'
        configs = nuga.validations.CanonicalEvaluatorBase.getSpaces(n, n, seed);
        list = arrayfun(@(c) feval(cls, c.Space, c.Name, trials, seed, verbose), configs, 'UniformOutput', false);
    case 'sylvester'
        spaces = nuga.validations.SylvesterEvaluatorBase.getSpacesFor(n, seed);
        list = cellfun(@(s) feval(cls, s, trials, seed, verbose), spaces, 'UniformOutput', false);
    otherwise
        configs = nuga.validations.WittEvaluatorBase.getSpaces(n, n);
        list = arrayfun(@(c) feval(cls, c.Space, c.Name, trials, seed, verbose), configs, 'UniformOutput', false);
end
end

% ========================================================================== suites

function names = suiteNames()
    %SUITENAMES The names of all suites, as in the Python command line.
names = {'cga-geometric-space-validations', 'canonical-cga-validations', 'canonical-cga-accuracy', ...
    'witt-cga-accuracy', 'cga-comparison', 'pseudo-euclidean', 'witt-robustness', 'rotor-tracer', ...
    'witt-converter', 'euclidean-validations', 'quadratic-space-validations', 'witt-metric-quadratic', ...
    'euclidean-metric-quadratic', 'spaces-oracle', 'subspaces-oracle', 'bivectors-oracle', ...
    'similitudes-oracle', 'cross-spaces-witt', 'cross-spaces-euclidean', 'cross-subspaces-witt', ...
    'cross-subspaces-euclidean', 'cross-bivectors-witt', 'cross-bivectors-euclidean', ...
    'cross-similitudes-witt', 'cross-similitudes-euclidean'};
end

function bad = runSuite(name, a, V)
%RUNSUITE One validations/__main__.py SUITES runner; prints '<name>: <bad> unexpected failures'.
% Suites whose class has its own command-line entry point (which prints the summary line):
switch name
    case 'cga-geometric-space-validations'
        bad = nuga.validations.CGaGeometricSpaceValidations.runCgaGeometricSpaceValidations(a.Min, a.Max);
        return;
    case 'canonical-cga-validations'
        bad = nuga.validations.CanonicalCGaValidations.runCanonicalCgaValidations(a.Min, a.Max);
        return;
    case 'canonical-cga-accuracy'
        bad = nuga.validations.CanonicalCGaAccuracyEvaluator.runCanonicalCgaAccuracy(a.Min, a.Max, a.Trials, a.Seed);
        return;
    case 'witt-cga-accuracy'
        bad = nuga.validations.WittCGaAccuracyEvaluator.runWittCgaAccuracy(a.Min, a.Max, a.Trials, a.Seed);
        return;
    case 'cga-comparison'
        bad = nuga.validations.CGaImplementationComparisonEvaluator.runCgaComparison(a.Min, a.Max, a.Trials, a.Seed);
        return;
    case 'pseudo-euclidean'
        bad = nuga.validations.PseudoEuclideanAccuracyEvaluator.runPseudoEuclidean(a.Min, a.Max, a.Trials, a.Seed, a.AllLines);
        return;
    case 'witt-metric-quadratic'
        bad = nuga.validations.WittMetricQuadraticValidations.runWittMetricQuadratic(a.Max);
        return;
    case 'euclidean-metric-quadratic'
        bad = nuga.validations.EuclideanMetricQuadraticValidations.runEuclideanMetricQuadratic(a.Max);
        return;
    case {'spaces-oracle', 'subspaces-oracle', 'bivectors-oracle', 'similitudes-oracle'}
        kind = strtok(name, '-');
        cls = [V upper(kind(1)) kind(2:end) 'AccuracyEvaluator'];
        bad = nuga.validations.AccuracyEvaluatorBase.oracleCli(cls, name, 'Trials', a.Trials, ...
            'Seed', a.Seed, 'Min', a.Min, 'Max', a.Max);
        return;
end
if startsWith(name, 'cross-')
    parts = strsplit(name, '-');                       % cross, <kind>, <family>
    kind = parts{2}; family = parts{3};
    cls = [V 'Quadratic' upper(kind(1)) kind(2:end) upper(family(1)) family(2:end) 'AccuracyEvaluator'];
    entry = ['runCross' upper(kind(1)) kind(2:end) upper(family(1)) family(2:end)];
    bad = feval([cls '.' entry], a.Min, a.Max, a.Trials, a.Seed);
    return;
end
% Suites the Python CLI runs inline:
switch name
    case 'witt-robustness'
        bad = 0;
        for n = max(a.Min, 2):a.Max
            for q = 1:floor(n / 2)
                e = nuga.validations.WittSpaceRobustnessEvaluator(n - q, q, a.Seed);
                fprintf('%s\n', e.runFullEvaluation());
                bad = bad + e.Errors.Count;
            end
        end
    case 'rotor-tracer'
        errors = nuga.validations.RotorPipelineTracer.trace(5, 2, a.Trials);
        values = struct2cell(errors);
        bad = sum(cellfun(@(v) ~(v < 1e-10), values));
    case 'witt-converter'
        nuga.validations.WittMetricConverterValidations.validateAll(a.Max, 'all');
        bad = 0;
    case 'euclidean-validations'
        nuga.validations.EuclideanValidations.validateAll(a.Min, a.Max, 10);
        bad = 0;
    case 'quadratic-space-validations'
        failures = nuga.validations.QuadraticSpaceValidations.validateAll(a.Max, [], [], false);
        bad = sum(arrayfun(@(f) isempty(f.KnownReason), failures));
end
fprintf('%s: %d unexpected failures\n', name, bad);
end
