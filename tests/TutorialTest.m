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
    %   Run time: about 30 s for the ten scripts (most of it in Parts 1, 2, 4, 7 and 8).

    properties (TestParameter)
        Script = {'NuGA_Tutorial', 'NuGA_Tutorial_Part1', 'NuGA_Tutorial_Part2', 'NuGA_Tutorial_Part3', ...
            'NuGA_Tutorial_Part4', 'NuGA_Tutorial_Part5', 'NuGA_Tutorial_Part6', 'NuGA_Tutorial_Part7', ...
            'NuGA_Tutorial_Part8', 'NuGA_Tutorial_Part9'}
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
