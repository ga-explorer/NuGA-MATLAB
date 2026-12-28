function results = runAllTests(varargin)
%RUNALLTESTS Run the NuGA-MATLAB test suite.
%   results = runAllTests()            every test in tests/
%   results = runAllTests('Kernels')   only test classes whose name contains 'Kernels'
%
%   Everything that the tests print, with warnings and failures, is also written to the text
%   file runAllTests_log.txt next to this function. Every run replaces this file.
%
%   The reference data come from NuGApy (tools/reference/*.py, tools/difftest/scenarios.py).

root = fileparts(mfilename('fullpath'));
addpath(root);
addpath(fullfile(root, 'tests'));
addpath(fullfile(root, 'tests', 'difftest'));

% The diary copies the Command Window to the log. The diary settings of the user come back at the
% end, also after an error or Ctrl+C.
logFile = fullfile(root, 'runAllTests_log.txt');
oldState = get(0, 'Diary');
oldFile = get(0, 'DiaryFile');
diary('off');
if isfile(logFile)
    delete(logFile);
end
diary(logFile);
restoreDiary = onCleanup(@() closeLog(oldState, oldFile));

fprintf('NuGA-MATLAB tests, %s, MATLAB %s, %s\n', datestr(now, 31), version, computer); %#ok<TNOW1,DATST>
if ~isempty(dbstatus)
    fprintf(['Note: breakpoints or "Pause on Errors" are set, so MATLAB can stop at a K>> prompt during the tests.\n' ...
        'To prevent this, enter "dbclear all" and start again.\n']);
end

% Many tests use bivectors without an exact decomposition on purpose. Without this, their
% warnings fill the log.
warnState = warning('off', 'nuga:NumericalAccuracyWarning');
restoreWarnings = onCleanup(@() warning(warnState));

suite = matlab.unittest.TestSuite.fromFolder(fullfile(root, 'tests'));
% MATLAB leaves out a test class that it cannot load, with only a warning. The last lines name these classes.
files = dir(fullfile(root, 'tests', '*Test.m'));
notLoaded = setdiff(erase({files.name}, '.m'), regexp({suite.Name}, '^\w+', 'match', 'once'));
if nargin >= 1
    keep = contains({suite.Name}, varargin{1});
    suite = suite(keep);
end
results = run(suite);
disp(table(results));

fprintf('%d tests: %d passed, %d failed, %d incomplete, %.0f s\n', numel(results), sum([results.Passed]), ...
    sum([results.Failed]), sum([results.Incomplete]), sum([results.Duration]));
notPassed = results(~[results.Passed]);
for k = 1:numel(notPassed)
    fprintf('  not passed: %s\n', notPassed(k).Name);
end
for k = 1:numel(notLoaded)
    fprintf('  NOT RUN, because MATLAB cannot load the class (see the warning at the start): %s\n', notLoaded{k});
end
fprintf('The complete output is in %s\n', logFile);
end

function closeLog(oldState, oldFile)
%CLOSELOG Close the log and restore the diary settings from before the run.
diary('off');
set(0, 'DiaryFile', oldFile);
set(0, 'Diary', oldState);
end
