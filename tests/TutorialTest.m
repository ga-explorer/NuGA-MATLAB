classdef TutorialTest < matlab.unittest.TestCase
    %TUTORIALTEST The tutorial scripts (tutorial/*.m) run without error and reproduce the NuGApy notebook.
    %   Every script runs in a clean workspace (the workspace of a function of its own), with
    %   figures invisible; its figures are closed afterwards. The checks of
    %   tests/data_tutorial.json are then evaluated in that workspace. The data come from
    %   tools/reference/gen_tutorial.py, which re-executes the code cells of
    %   NuGApy_Complete_Tutorial.ipynb and, after each cell, evaluates a Python expression at full
    %   precision; it asserts that the notebook's stored output prints that value, so every
    %   reference is tied to the notebook as distributed. Each check also holds the MATLAB
    %   expression that computes the same quantity from the variables of the tutorial script.
    %
    %   Parts 10 and 11 are not in the notebook. Their references were computed with NuGApy or by hand.
    %
    %   Only deterministic results are compared: NumPy and MATLAB random streams differ, so values
    %   that depend on random input are not checked. Check kinds:
    %     num       max|m - r| <= rtol * max|r| + atol (rtol 1e-10 by default);
    %     abs       the same on absolute values (signs of eigenvector or singular-vector columns
    %               are LAPACK's choice);
    %     bool      equal logical values;
    %     text      equal strings (GA text, tolerance repr, CGA kinds, class names);
    %     error     identifier nuga:<Python exception> and the same message;
    %     error_id  identifier only (the message quotes a 0-based index in Python, 1-based here).
    %
    %   Run time: about 30 s for the thirteen scripts (most of it in Parts 1, 2, 4, 7 and 8).

    properties (TestParameter)
        Script = {'NuGA_Tutorial', 'NuGA_Tutorial_Part1', 'NuGA_Tutorial_Part2', 'NuGA_Tutorial_Part3', ...
            'NuGA_Tutorial_Part4', 'NuGA_Tutorial_Part5', 'NuGA_Tutorial_Part6', 'NuGA_Tutorial_Part7', ...
            'NuGA_Tutorial_Part8', 'NuGA_Tutorial_Part9', 'NuGA_Tutorial_Part10', 'NuGA_Tutorial_Part11', ...
            'NuGA_Tutorial_Part12', 'NuGA_Tutorial_Part13'}
    end

    properties
        Checks          % struct array of the decoded checks
        TutorialFolder  % absolute path of tutorial/
    end

    methods (TestClassSetup)
        function setup(testCase)
            here = fileparts(mfilename('fullpath'));
            root = fileparts(here);
            testCase.TutorialFolder = fullfile(root, 'tutorial');
            if isempty(which('nuga.GrassmannSpace'))
                addpath(root);
                testCase.addTeardown(@() rmpath(root));
            end
            data = jsondecode(fileread(fullfile(here, 'data_tutorial.json')));
            testCase.Checks = data.checks;
            visible = get(groot, 'DefaultFigureVisible');
            set(groot, 'DefaultFigureVisible', 'off');
            testCase.addTeardown(@() set(groot, 'DefaultFigureVisible', visible));
        end
    end

    methods (Test)
        function runsAndMatchesNotebook(testCase, Script)
            checks = testCase.Checks(strcmp({testCase.Checks.part}, Script));
            figuresBefore = findall(groot, 'Type', 'figure');
            scriptPath = fullfile(testCase.TutorialFolder, [Script, '.m']);
            checks = [checks(:); newChecks(Script)];
            [values, evalErrors, runError] = runAndEvaluate(scriptPath, {checks.matlab});
            close(setdiff(findall(groot, 'Type', 'figure'), figuresBefore));
            testCase.assertEmpty(runError, sprintf('%s raised an error: %s', Script, runError));

            compared = 0;
            worst = 0;
            worstId = '-';
            worstZero = 0;
            for k = 1:numel(checks)
                c = checks(k);
                if ~isempty(evalErrors{k})
                    testCase.verifyFail(sprintf('%s (cell %d): evaluating "%s" failed: %s', ...
                        c.id, c.cell, c.matlab, evalErrors{k}));
                    continue;
                end
                [ok, detail, count, difference, zeroDifference] = compareCheck(c, values{k});
                testCase.verifyTrue(ok, sprintf('%s (notebook cell %d): %s\n  MATLAB: %s\n  notebook prints: %s', ...
                    c.id, c.cell, detail, c.matlab, strjoin(cellstr(c.printed), ' / ')));
                compared = compared + count;
                if difference > worst
                    worst = difference;
                    worstId = c.id;
                end
                worstZero = max(worstZero, zeroDifference);
            end
            testCase.log(matlab.unittest.Verbosity.Terse, sprintf(['%s: %d checks, %d values compared; largest ', ...
                'relative difference %.3g (%s); largest absolute difference on zero references %.3g'], ...
                Script, numel(checks), compared, worst, worstId, worstZero));
        end
    end
end

function checks = newChecks(script)
%NEWCHECKS The checks of the parts that are not in the notebook.
g = (1 + sqrt(5)) / 2;
switch script
    case 'NuGA_Tutorial_Part10'
        list = {'slope.scalarPart()', 4, 1e-10; 'velocity', [2.153322; 0; -2.315859], 1e-6; 'halfAngle', pi / 8, 1e-10
            'motion.Translation', [0; 0; 0.3], 1e-10; 'gaussian', cos(0.9) / (3 + cos(0.9)), 1e-5; 'third.toString()', '6 e2', 0};
    case 'NuGA_Tutorial_Part11'
        list = {'walkMean', [3.2; 2], 1e-10; 'goldenVariance', g, 1e-8; 'rangeMean', [3.109091; 4.145455], 1e-6
            'position', [1.482886; 0.069380; 0.000191], 2e-6; 'sequences', [0.2; 0.2; 0.8], 1e-6
            '[ellipse.SemiMajor; abs(ellipse.SemiMinor)]', [1.224745; 0.812404], 1e-6; 'filterDifference', 0, 1e-10; 'safe', 0.049876, 1e-6
            'positionErrors(1) > 0.2 && all(positionErrors(2:3) < 0.1)', true, 0; 'pointWeights(2) < 0.01', true, 0
            'all(abs(found - [0.04; 0.25]) < 4 * foundDeviations)', true, 0};
    case 'NuGA_Tutorial_Part12'
        list = {'imageOfVector', [5; 4; 7], 1e-12; 'kernelGrade', 1, 0; 'bothSides', [15, 15], 1e-12; 'stretches', [1.370899; 0.787804], 1e-6
            'areaFactor', 1.08, 1e-12; 'turnAngle', -13.392498, 1e-6; 'kinds.Rotation', true, 0; 'halfError < 1e-13', true, 0
            'best', [0.970588; 2.058824], 1e-6; 'found.Translation', [0.1106; -0.1899; 6.0043], 1e-3
            '[found.Calibration(1, 1); found.Calibration(2, 2)]', [801.1; 800.4], 0.1; 'wrongWeight < 0.001', true, 0
            'solution', [1; 1; 1], 1e-12; 'isometryDistance', 1.197785, 1e-5; 'diag(meanMap.Matrix)', [1.048809; 1.046635; 0.974004], 1e-5
            'coneError < 3e-5', true, 0; 'frequencies', [2.374612; 6.099210; 8.802259], 1e-5; 'correlations.signature()', [2, 1, 0], 0
            'nearest.Matrix(1, :)', [1.040718, 0.837714, 0.240718], 1e-5};
    case 'NuGA_Tutorial_Part13'
        list = {'torusArea', 8 * pi^2, 1e-9; 'torusVolume', 4 * pi^2, 1e-9; 'peak.Value', 312.659303, 1e-5; 'peak.Error < 1e-6', true, 0
            'isClosedSurface', true, 0; 'brick.Mass', 47.1, 1e-10; 'principalMoments', [0.19625; 0.3925; 0.51025], 1e-10
            'work', -0.270476, 1e-6; 'workFromPotential', -0.270476, 1e-6; 'isConservative', true, 0
            '[ringVoltage, diskFlux]', [pi^2 / 2, pi^2 / 2], 1e-10; 'sweptAreas', [497746.086, 433924.978], 1e-2};
    otherwise
        list = cell(0, 3);
end
checks = repmat(struct('id', '', 'part', script, 'cell', 0, 'matlab', '', 'kind', 'num', 'value', [], 'rtol', 0, 'atol', 0, 'printed', '-'), ...
    size(list, 1), 1);
for k = 1:size(list, 1)
    checks(k).id = sprintf('%s_%d', script, k);
    [checks(k).matlab, checks(k).value, checks(k).atol] = list{k, :};
    if ischar(list{k, 2}), checks(k).kind = 'text'; end
end
end

function [zzValues, zzEvalErrors, zzRunError] = runAndEvaluate(zzScriptPath, zzExpressions)
%RUNANDEVALUATE Run a script in this function's (clean) workspace, then evaluate expressions there.
zzValues = cell(size(zzExpressions));
zzEvalErrors = cell(size(zzExpressions));
zzRunError = '';
try
    evalc('run(zzScriptPath)');
catch zzErr
    zzRunError = sprintf('%s: %s', zzErr.identifier, zzErr.message);
    return;
end
for zzK = 1:numel(zzExpressions)
    try
        zzValues{zzK} = eval(zzExpressions{zzK});
    catch zzErr
        zzEvalErrors{zzK} = sprintf('%s: %s', zzErr.identifier, zzErr.message);
    end
end
end

function [ok, detail, count, difference, zeroDifference] = compareCheck(c, actual)
%COMPARECHECK Compare a MATLAB value with the notebook reference of one check.
%   count is the number of scalar values compared. For numbers, difference is the relative
%   difference max|m - r| / max|r|, and zeroDifference the absolute difference when every
%   reference entry is zero up to rounding (|r| <= 1e-12), where a relative measure is meaningless.
difference = 0;
zeroDifference = 0;
detail = '';
reference = c.value;
switch c.kind
    case {'num', 'abs'}
        [ok, detail, count, difference, zeroDifference] = compareNumbers(double(actual), double(reference), ...
            strcmp(c.kind, 'abs'), c.rtol, c.atol);
    case 'bool'
        actual = logical(actual);
        reference = logical(reference);
        count = numel(reference);
        ok = numel(actual) == numel(reference) && isequal(actual(:), reference(:));
        if ~ok
            detail = sprintf('MATLAB %s, notebook %s', mat2str(actual(:)'), mat2str(reference(:)'));
        end
    case 'text'
        actual = string(actual);
        reference = string(reference);
        count = numel(reference);
        ok = numel(actual) == numel(reference) && all(actual(:) == reference(:));
        if ~ok
            detail = sprintf('MATLAB "%s", notebook "%s"', strjoin(actual, '", "'), strjoin(reference, '", "'));
        end
    case {'error', 'error_id'}
        count = 1;
        expectedId = ['nuga:', reference{1}];
        ok = strcmp(actual{1}, expectedId);
        if strcmp(c.kind, 'error')
            ok = ok && strcmp(actual{2}, reference{2});
        end
        if ~ok
            detail = sprintf('MATLAB %s "%s", notebook %s "%s"', actual{1}, actual{2}, expectedId, reference{2});
        end
    otherwise
        count = 0;
        ok = false;
        detail = sprintf('unknown check kind "%s"', c.kind);
end
end

function [ok, detail, count, difference, zeroDifference] = compareNumbers(actual, reference, useAbs, rtol, atol)
%COMPARENUMBERS max|actual - reference| <= rtol * max|reference| + atol (vectors in any orientation).
count = numel(reference);
detail = '';
difference = Inf;
zeroDifference = 0;
sameShape = isequal(size(actual), size(reference)) || ...
    (isvector(actual) && isvector(reference) && numel(actual) == numel(reference));
if ~sameShape
    ok = false;
    detail = sprintf('size %s, notebook size %s', mat2str(size(actual)), mat2str(size(reference)));
    return;
end
actual = actual(:);
reference = reference(:);
if useAbs
    actual = abs(actual);
    reference = abs(reference);
end
err = max(abs(actual - reference), [], 'omitnan');
if any(isnan(actual))
    err = Inf;
end
scale = max(abs(reference));
ok = err <= rtol * scale + atol;
if scale > 1e-12
    difference = err / scale;
else
    difference = 0;
    zeroDifference = err;
end
if ~ok
    detail = sprintf('max difference %.3g (allowed %.3g); MATLAB %s, notebook %s', err, rtol * scale + atol, ...
        mat2str(actual', 17), mat2str(reference', 17));
end
end
