classdef RunValidationsTest < matlab.unittest.TestCase
    %RUNVALIDATIONSTEST Smoke test of nuga.validations.runValidations (the python -m nuga.validations port).
    %   Runs the fast evaluators and suites with 2 trials and checks the printed summary lines;
    %   the numerical content of each evaluator is tested in the Validations*Test classes.

    properties (TestParameter)
        Evaluator = {'euclidean-bivector', 'euclidean-similitude', 'canonical-bivector', 'witt-similitude'}
        Suite = {'canonical-cga-validations', 'canonical-cga-accuracy', 'pseudo-euclidean', ...
            'rotor-tracer', 'quadratic-space-validations', 'cross-bivectors-euclidean', ...
            'cross-similitudes-euclidean', 'cross-spaces-euclidean'}
    end

    methods (TestClassSetup)
        function addRoot(tc)
            root = fileparts(fileparts(mfilename('fullpath')));
            tc.applyFixture(matlab.unittest.fixtures.PathFixture(root));
        end
    end

    methods (Test)
        function listsNames(tc)
            text = evalc('bad = nuga.validations.runValidations();');
            tc.verifyEqual(bad, 0);
            tc.verifySubstring(text, 'witt-space');
            tc.verifySubstring(text, 'cross-similitudes-euclidean');
            tc.verifySubstring(text, 'spaces-oracle');
        end

        function evaluatorSummary(tc, Evaluator)
            text = evalc('bad = nuga.validations.runValidations(Evaluator, ''Trials'', 2, ''Min'', 2, ''Max'', 3);');
            tc.verifyEqual(bad, 0, Evaluator);
            tc.verifyNotEmpty(regexp(text, [Evaluator ' n=2: \d+ result lines, 0 above tolerance'], 'once'));
            tc.verifyNotEmpty(regexp(text, [Evaluator ' n=3: \d+ result lines, 0 above tolerance'], 'once'));
        end

        function allLines(tc)
            text = evalc(['nuga.validations.runValidations(''euclidean-similitude'', ''Trials'', 2, ' ...
                '''Min'', 2, ''Max'', 2, ''AllLines'', true);']);
            tc.verifyNotEmpty(regexp(text, 'euclidean-similitude n= 2 PASS max=', 'once'));
        end

        function suiteSummary(tc, Suite)
            text = evalc('bad = nuga.validations.runValidations(Suite, ''Trials'', 2, ''Min'', 2, ''Max'', 3);');
            tc.verifyEqual(bad, 0, Suite);
            tc.verifyNotEmpty(strfind(text, sprintf('%s: 0 unexpected failures', Suite)));
            tc.verifyEqual(numel(strfind(text, 'unexpected failures')), 1, 'one summary line');
        end

        function unknownName(tc)
            tc.verifyError(@() nuga.validations.runValidations('no-such-suite'), 'nuga:ValueError');
        end
    end
end
