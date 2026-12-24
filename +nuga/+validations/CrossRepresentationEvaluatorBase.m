classdef CrossRepresentationEvaluatorBase < handle
    %CROSSREPRESENTATIONEVALUATORBASE Reporting plumbing shared by the cross-representation evaluators.
    %   Port of cross_rep_common.CrossRepresentationEvaluatorBase: C#-formatted console lines
    %   (through the Out function handle) and one nuga.validations.BenchmarkResult per
    %   representation and benchmark (Results, a cell array).
    %
    %   Subclasses call obj@nuga.validations.CrossRepresentationEvaluatorBase(spaceName, dimensions,
    %   trials, seed), draw inputs from the Hidden Random source (nuga.validations.CsRandom seeded
    %   with seed + dimensions, as in C#) and override comparedNamesImpl for ComparedNames.
    %   Out defaults to printing a line on the console; set it to @(s) [] to silence the run, or to
    %   any function of one char argument to capture the lines.

    properties (SetAccess = protected)
        SpaceName = ''
        Dimensions = 0
        Trials = 1000
        Seed = 42
        DisplayTolerance = nuga.validations.CrossRepCommon.DISPLAY_TOLERANCE
        Results = {}            % cell of nuga.validations.BenchmarkResult
    end

    properties
        Out = @(s) fprintf('%s\n', s)   % line sink (Python self.out = print)
    end

    properties (Hidden, SetAccess = protected)
        Random                  % nuga.validations.CsRandom (Python _random)
    end

    properties (Dependent)
        ComparedNames           % names of the compared representations (subclasses: comparedNamesImpl)
    end

    methods
        function obj = CrossRepresentationEvaluatorBase(spaceName, dimensions, trials, seed)
            %CROSSREPRESENTATIONEVALUATORBASE CrossRepresentationEvaluatorBase(spaceName, dimensions, trials, seed).
            if nargin == 0
                return;
            end
            obj.SpaceName = char(spaceName);
            obj.Dimensions = double(dimensions);
            obj.Trials = double(trials);
            obj.Seed = double(seed);
            obj.Random = nuga.validations.CsRandom(obj.Seed + obj.Dimensions);
            obj.Results = {};
        end

        function names = get.ComparedNames(obj)
            names = obj.comparedNamesImpl();
        end

        function printResults(obj, testName, statistics)
            %PRINTRESULTS Header line, one printLine per representation (recorded), blank line.
            %   statistics: a nuga.validations.PerSpaceStatistics.
            if ~isempty(obj.SpaceName)
                prefix = sprintf('[%s] ', obj.SpaceName);
            else
                prefix = '';
            end
            obj.Out(sprintf('\n%sDimension: %d, [%s]', prefix, obj.Dimensions, testName));
            for k = 1:numel(statistics.Names)
                name = statistics.Names{k};
                obj.printLine(name, statistics.item(name), testName);
            end
            obj.Out('');
        end

        function printLine(obj, name, stats, testName, record)
            %PRINTLINE One "name | min | median | max | outlier-ratio" line; records a BenchmarkResult unless record is false.
            %   printLine(name, stats, testName, record = true)
            if nargin < 5 || isempty(record)
                record = true;
            end
            f = @nuga.validations.CrossRepCommon.formatE;
            maxError = stats.getMax();
            obj.Out(sprintf('  %-9s | min %s | median %s | max %s | outlier-ratio %s%s', name, ...
                f(stats.getMin(), 12, 5), f(stats.getMedian(), 12, 5), f(maxError, 12, 5), ...
                f(stats.getModifiedZScoreOutlierRatio(), 9, 5), obj.flag(maxError)));
            if record
                obj.Results{end + 1} = nuga.validations.BenchmarkResult(obj.Dimensions, ...
                    sprintf('%s [%s]', testName, name), stats, obj.DisplayTolerance, obj.SpaceName);
            end
        end

        function printReferenceLine(obj, label, stats, testName)
            %PRINTREFERENCELINE One "label | min | median | max" line (recorded), then a blank line.
            f = @nuga.validations.CrossRepCommon.formatE;
            maxError = stats.getMax();
            obj.Out(sprintf('  %-9s | min %s | median %s | max %s%s', label, f(stats.getMin(), 12, 5), ...
                f(stats.getMedian(), 12, 5), f(maxError, 12, 5), obj.flag(maxError)));
            obj.Results{end + 1} = nuga.validations.BenchmarkResult(obj.Dimensions, ...
                sprintf('%s [%s]', testName, label), stats, obj.DisplayTolerance, obj.SpaceName);
            obj.Out('');
        end

        function recordSingle(obj, testName, label, value)
            %RECORDSINGLE Record a one-value BenchmarkResult (nothing is printed).
            stats = nuga.validations.DataStatistics();
            stats.add(value);
            obj.Results{end + 1} = nuga.validations.BenchmarkResult(obj.Dimensions, ...
                sprintf('%s [%s]', testName, label), stats, obj.DisplayTolerance, obj.SpaceName);
        end

        function printBreakdown(obj, name, entries)
            %PRINTBREAKDOWN "<name> draw breakdown (trial 0):" and one line per (check, error) entry.
            %   entries: struct array with fields Check and Error, or a k x 2 cell {check, error}.
            [checks, errors] = nuga.validations.CrossRepresentationEvaluatorBase.entryList(entries);
            obj.Out(sprintf('  %s draw breakdown (trial 0):', name));
            for k = 1:numel(checks)
                obj.Out(sprintf('    %-32s %s', checks{k}, nuga.validations.CrossRepCommon.formatE(errors(k), 12, 5)));
            end
            obj.Out('');
        end

        function printWorstPerCheck(obj, name, worst)
            %PRINTWORSTPERCHECK "<name> worst per check (all trials):" and one flagged line per check.
            %   worst: containers.Map check -> worst value (its keys iterate in sorted order), or a
            %   struct array (Check, Error) / k x 2 cell in the order to print.
            if isa(worst, 'containers.Map')
                checks = worst.keys();
                errors = cell2mat(worst.values());
            else
                [checks, errors] = nuga.validations.CrossRepresentationEvaluatorBase.entryList(worst);
            end
            obj.Out(sprintf('  %s worst per check (all trials):', name));
            for k = 1:numel(checks)
                obj.Out(sprintf('    %-44s %s%s', checks{k}, ...
                    nuga.validations.CrossRepCommon.formatE(errors(k), 12, 5), obj.flag(errors(k))));
            end
            obj.Out('');
        end

        function f = failures(obj)
            %FAILURES The results that did not pass (cell of BenchmarkResult).
            f = obj.Results(cellfun(@(r) ~r.Passed, obj.Results));
        end
    end

    methods (Hidden)
        function s = flag(obj, value)
            %FLAG '  [> display tolerance]' when value exceeds the display tolerance or is NaN, '' otherwise.
            if value > obj.DisplayTolerance || isnan(value)
                s = '  [> display tolerance]';
            else
                s = '';
            end
        end

        function names = comparedNamesImpl(obj) %#ok<STOUT,MANU>
            %COMPAREDNAMESIMPL Overridden by subclasses (Python raises NotImplementedError).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end
    end

    methods (Static, Hidden)
        function [checks, errors] = entryList(entries)
            %ENTRYLIST Checks (cell) and errors (vector) of a struct array (Check, Error) or a k x 2 cell.
            if isstruct(entries)
                checks = {entries.Check};
                errors = [entries.Error];
            elseif iscell(entries)
                checks = entries(:, 1)';
                errors = cell2mat(entries(:, 2))';
            else
                checks = {};
                errors = [];
            end
        end
    end
end
