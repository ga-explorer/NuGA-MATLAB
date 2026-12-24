classdef AccuracyEvaluatorBase < handle
    %ACCURACYEVALUATORBASE Base class of the oracle accuracy evaluators (port of validations/evaluator_base.py).
    %   Port of AccuracyEvaluatorBase.cs. A derived evaluator supplies the frames, contestants,
    %   input strata, the problem generator and transports, and the catalog of operations (by
    %   overriding the Hidden hooks below); the base class runs the trials, scores every
    %   contestant against the double-double oracle and reports per-operation statistics,
    %   paired win rates, defects and coverage.
    %
    %   Needs the Symbolic Math Toolbox (the oracle is vpa arithmetic, nuga.validations.DD);
    %   the nuga library never does.
    %
    %   A derived evaluator overrides (Hidden methods, Python names in parentheses):
    %     contestantsImpl     (contestants)    1 x k cell of nuga.validations.Contestant
    %     homeFramesImpl      (home_frames)    1 x f cell of nuga.validations.OracleFrame
    %     strataImpl          (strata)         1 x s cellstr
    %     catalogImpl         (catalog)        1 x o cell of nuga.validations.Operation
    %     coveredApiTypesImpl (covered_api_types) cellstr of class names (default {})
    %   and the methods generate(random, home, stratum), toProblem(input, frame),
    %   transport(problem, source, target), round(problem), perturb(problem, random, delta).
    %   The properties Contestants, HomeFrames, Strata, Catalog, CoveredApiTypes read them.
    %
    %   Numbering. Trial numbers (0 .. Trials-1), stratum codes (0 .. numel(Strata)-1) and
    %   home-frame codes are 0-based, exactly as in Python: they are seeds and report labels
    %   (replayTrial("Slerp", 5) replays Python's trial 5), not MATLAB indices. Index Strata
    %   with stratum + 1. Summary.WorstTrial is -1 when there is no trial (Python's marker).
    %
    %   Private Python helpers: _FrameTrial, _FrameTruth and _Summary are structs built by the
    %   Static Hidden factories frameTrial, frameTruth and summary (fields in UpperCamelCase);
    %   module functions (mix_seed, fmt, _int32, _string_hash, _snake, _quantile, _summarize,
    %   _sign_test_p, _splitmix) are Static (Hidden for the private ones) and EPS / _FAILURES
    %   are Constant properties (EPS, FAILURES).
    %
    %   Running a set of configurations (the CLI path of validations/__main__.py) is
    %   runOracleBenchmarks / oracleCli; each oracle exposes them as its own runFullBenchmarks /
    %   cli (see nuga.validations.BivectorsAccuracyEvaluator).

    properties (Constant)
        EPS = 2.220446049250313e-16     % unit roundoff used by the reports (2^-52)
    end

    properties (Constant, Hidden)
        FAILURES = [nuga.validations.Outcome.WRONG_DECISION, nuga.validations.Outcome.STRUCTURAL, ...
            nuga.validations.Outcome.MISSING_THROW, nuga.validations.Outcome.UNEXPECTED_THROW]   % _FAILURES
    end

    properties (SetAccess = protected)
        Title
        ConfigurationName
        Dimensions
        Trials
        Seed
    end

    properties
        PerturbationCount = 2
        PerturbationSize = 2 ^ -60
        AmbiguityFactor = 1e3
        TieRelative = 0.25
        TieAbsolute = 0.5
        Significance = 0.01
        DefectThreshold = 10.0
        PrintStrata = false
        CsvPath = []                        % path of a CSV file to append to ([]: none)
        Out = @(s) fprintf('%s\n', s)       % line sink (Python self.out = print)
    end

    properties (Dependent)
        Contestants
        HomeFrames
        Strata
        Catalog
        CoveredApiTypes
    end

    properties (Hidden, SetAccess = protected)
        Records = {}                % o x c cell of TrialRecord arrays (Python _records)
        GenerationFailures = 0      % Python _generation_failures
    end

    methods
        function obj = AccuracyEvaluatorBase(title, configurationName, dimensions, trials, seed)
            %ACCURACYEVALUATORBASE AccuracyEvaluatorBase(title, configurationName, dimensions, trials, seed).
            obj.Title = title;
            obj.ConfigurationName = configurationName;
            obj.Dimensions = double(dimensions);
            obj.Trials = double(trials);
            obj.Seed = double(seed);
            obj.Records = {};
            obj.GenerationFailures = 0;
        end

        function c = get.Contestants(obj)
            c = obj.contestantsImpl();
        end

        function f = get.HomeFrames(obj)
            f = obj.homeFramesImpl();
        end

        function s = get.Strata(obj)
            s = obj.strataImpl();
        end

        function c = get.Catalog(obj)
            c = obj.catalogImpl();
        end

        function t = get.CoveredApiTypes(obj)
            t = obj.coveredApiTypesImpl();
        end

        % ------------------------------------------------------------ problem hooks (derived)

        function x = generate(obj, random, home, stratum) %#ok<INUSD,STOUT>
            %GENERATE The input of a trial in the home frame (random: nuga.validations.CsRandom).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function p = toProblem(obj, input, frame) %#ok<INUSD,STOUT>
            %TOPROBLEM The double input as a DD problem in frame.
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function p = transport(obj, problem, source, target) %#ok<INUSD,STOUT>
            %TRANSPORT The problem moved from frame source to frame target in DD.
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function x = round(obj, problem) %#ok<INUSD,STOUT>
            %ROUND The DD problem rounded to the double input a contestant receives.
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function p = perturb(obj, problem, random, delta) %#ok<INUSD,STOUT>
            %PERTURB The problem with relative perturbations of size delta (for kappa).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        % ------------------------------------------------------------ trial layout

        function s = trialSeed(obj, trial)
            %TRIALSEED Seed of trial (0-based): mixSeed(Seed, Dimensions, |name|, hash(name), trial).
            s = nuga.validations.AccuracyEvaluatorBase.mixSeed(obj.Seed, obj.Dimensions, ...
                numel(obj.ConfigurationName), ...
                nuga.validations.AccuracyEvaluatorBase.stringHash(obj.ConfigurationName), trial);
        end

        % ------------------------------------------------------------ running

        function run(obj)
            %RUN Run all trials, score every contestant, print the report (and append the CSV).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            obj.GenerationFailures = 0;
            catalog = obj.Catalog;
            contestants = obj.Contestants;
            obj.Records = repmat({nuga.validations.TrialRecord.empty(1, 0)}, numel(catalog), numel(contestants));
            consensusKind = nuga.validations.OperationKind.CONSENSUS;
            for trial = 0:obj.Trials - 1
                [stratum, home] = obj.trialLayout(trial);
                frames = obj.prepareTrial(trial);
                if isempty(frames)
                    obj.GenerationFailures = obj.GenerationFailures + 1;
                    continue;
                end
                for o = 1:numel(catalog)
                    operation = catalog{o};
                    if operation.Kind == consensusKind
                        consensus = obj.scoreConsensus(operation, frames, trial, stratum, home);
                        for c = 1:numel(contestants)
                            if ~isempty(consensus{c})
                                obj.Records{o, c}(end + 1) = consensus{c};
                            end
                        end
                        continue;
                    end
                    truths = cell(1, numel(frames));
                    for f = 1:numel(frames)
                        truths{f} = obj.computeTruth(operation, frames{f});
                    end
                    for c = 1:numel(contestants)
                        contestant = contestants{c};
                        f = nuga.validations.AccuracyEvaluatorBase.frameTrialIndex(frames, contestant.Frame);
                        truth = truths{f};
                        if isempty(truth.Algorithmic) && ~truth.Failed
                            continue;
                        end
                        record = obj.scoreContestant(operation, contestant, frames{f}, truth, trial, stratum, home);
                        obj.Records{o, c}(end + 1) = record;
                    end
                end
            end
            obj.printReport();
            if ~isempty(obj.CsvPath)
                obj.writeCsv(obj.CsvPath);
            end
        end

        function r = records(obj)
            %RECORDS The records of the last run: struct array (Operation, Contestant, Records) in Python's order.
            catalog = obj.Catalog;
            contestants = obj.Contestants;
            r = struct('Operation', {}, 'Contestant', {}, 'Records', {});
            for o = 1:size(obj.Records, 1)
                for c = 1:size(obj.Records, 2)
                    r(end + 1) = struct('Operation', catalog{o}.Name, 'Contestant', contestants{c}.Name, ...
                        'Records', obj.Records{o, c}); %#ok<AGROW>
                end
            end
        end

        function out = failures(obj)
            %FAILURES Struct array (Operation, Contestant, Summary) of every operation with failures in the last run.
            catalog = obj.Catalog;
            contestants = obj.Contestants;
            out = struct('Operation', {}, 'Contestant', {}, 'Summary', {});
            for o = 1:size(obj.Records, 1)
                for c = 1:size(obj.Records, 2)
                    s = nuga.validations.AccuracyEvaluatorBase.summarize(obj.Records{o, c});
                    if s.Failures > 0
                        out(end + 1) = struct('Operation', catalog{o}.Name, 'Contestant', contestants{c}.Name, ...
                            'Summary', s); %#ok<AGROW>
                    end
                end
            end
        end

        function replayTrial(obj, operationName, trial)
            %REPLAYTRIAL Print the truth, every contestant's result and its score for one trial (0-based).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            epsilon = nuga.validations.AccuracyEvaluatorBase.EPS;
            fmt = @nuga.validations.AccuracyEvaluatorBase.fmt;
            catalog = obj.Catalog;
            operation = [];
            for o = 1:numel(catalog)
                if strcmp(catalog{o}.Name, operationName)
                    operation = catalog{o};
                    break;
                end
            end
            if isempty(operation)
                error('nuga:ValueError', 'Unknown operation ''%s''.', operationName);
            end
            [stratum, home, homeFrame] = obj.trialLayout(trial);
            out = obj.Out;
            strata = obj.Strata;
            out(sprintf('--- Replay [%s] %s: ''%s'', trial %d (stratum %s, home frame %s, seed %d) ---', ...
                obj.ConfigurationName, obj.Title, operationName, trial, strata{stratum + 1}, homeFrame.Name, ...
                obj.trialSeed(trial)));
            frames = obj.prepareTrial(trial);
            if isempty(frames)
                out('  The problem generator failed for this trial.');
                return;
            end
            contestants = obj.Contestants;
            if operation.Kind == nuga.validations.OperationKind.CONSENSUS
                consensus = obj.scoreConsensus(operation, frames, trial, stratum, home);
                for c = 1:numel(contestants)
                    r = consensus{c};
                    if isempty(r)
                        text = 'not applicable';
                    elseif isempty(r.Detail)
                        text = r.Outcome.Value;
                    else
                        text = [r.Outcome.Value, '; ', r.Detail];
                    end
                    out([sprintf('    %-10s ', contestants{c}.Name), text]);
                end
                out('');
                return;
            end
            for f = 1:numel(frames)
                frameTrial = frames{f};
                truth = obj.computeTruth(operation, frameTrial);
                if isempty(truth.Algorithmic)
                    truthText = 'not applicable';
                else
                    truthText = truth.Algorithmic.describe();
                end
                line = sprintf('  Frame %s: truth %s; κ = %s; transport floor = %s eps', frameTrial.Frame.Name, ...
                    truthText, fmt(truth.Kappa), fmt(truth.Floor / epsilon));
                if truth.Failed
                    line = [line, '; oracle failed: ', truth.FailureMessage]; %#ok<AGROW>
                end
                out(line);
                for c = 1:numel(contestants)
                    contestant = contestants{c};
                    if contestant.Frame ~= frameTrial.Frame
                        continue;
                    end
                    if isempty(truth.Algorithmic) && ~truth.Failed
                        continue;
                    end
                    [record, actual, thrown] = obj.scoreContestant(operation, contestant, frameTrial, truth, ...
                        trial, stratum, home);
                    line = sprintf('    %-10s %-16s alg %s eps, e2e %s eps, normalised %s', contestant.Name, ...
                        record.Outcome.Value, fmt(record.Algorithmic / epsilon), fmt(record.EndToEnd / epsilon), ...
                        fmt(record.Normalized));
                    if ~isempty(record.Detail)
                        line = [line, '; ', record.Detail]; %#ok<AGROW>
                    end
                    out(line);
                    if ~isempty(thrown)
                        desc = ['threw ', nuga.validations.Harness.exceptionText(thrown)];
                    elseif ~isempty(actual)
                        desc = actual.describe();
                    else
                        desc = '';
                    end
                    out(['               actual: ', desc]);
                end
            end
            out('');
        end

        function printCoverage(obj)
            %PRINTCOVERAGE List the public members of the covered API classes that no operation covers.
            %   Members are the public, visible methods and properties a class defines itself
            %   (Python: vars(type)), without the constructor, toString and disp; Covers hold
            %   MATLAB member names.
            excluded = {'equals', 'getHashCode', 'toString', 'getType', 'deconstruct', 'disp'};
            members = {};
            types = obj.CoveredApiTypes;
            for t = 1:numel(types)
                mc = meta.class.fromName(types{t});
                if isempty(mc)
                    continue;
                end
                shortName = regexprep(mc.Name, '^.*\.', '');
                for k = 1:numel(mc.MethodList)
                    m = mc.MethodList(k);
                    if m.DefiningClass ~= mc || m.Hidden || ~(ischar(m.Access) && strcmp(m.Access, 'public')) ...
                            || strcmp(m.Name, shortName) || strcmp(m.Name, 'empty')
                        continue;
                    end
                    members{end + 1} = m.Name; %#ok<AGROW>
                end
                for k = 1:numel(mc.PropertyList)
                    p = mc.PropertyList(k);
                    if p.DefiningClass ~= mc || p.Hidden || ~(ischar(p.GetAccess) && strcmp(p.GetAccess, 'public'))
                        continue;
                    end
                    members{end + 1} = p.Name; %#ok<AGROW>
                end
            end
            members = setdiff(unique(members), excluded);
            catalog = obj.Catalog;
            covered = {};
            for o = 1:numel(catalog)
                covered = [covered, catalog{o}.Covers]; %#ok<AGROW>
            end
            covered = unique(covered);
            uncovered = sort(setdiff(members, covered));
            unknown = sort(setdiff(covered, members));
            out = obj.Out;
            out(sprintf('--- API coverage of %s: %d/%d public members covered by %d operations ---', obj.Title, ...
                numel(members) - numel(uncovered), numel(members), numel(catalog)));
            if isempty(uncovered)
                out('    every public member is covered');
            else
                out(['    not covered: ', strjoin(uncovered, ', ')]);
            end
            if ~isempty(unknown)
                out(['    covers naming no public member: ', strjoin(unknown, ', ')]);
            end
            out('');
        end

        % ------------------------------------------------------------ reporting

        function printReport(obj)
            %PRINTREPORT Print the per-operation table, the paired verdicts and the defect candidates.
            fmt = @nuga.validations.AccuracyEvaluatorBase.fmt;
            catalog = obj.Catalog;
            contestants = obj.Contestants;
            strata = obj.Strata;
            frames = obj.HomeFrames;
            out = obj.Out;
            nameWidth = 40;
            cellWidth = 45;
            out('');
            frameNames = cellfun(@(f) f.Name, frames, 'UniformOutput', false);
            out(sprintf('=== %s accuracy [%s] n=%d, %d trials, strata: %s; home frames: %s ===', obj.Title, ...
                obj.ConfigurationName, obj.Dimensions, obj.Trials, strjoin(strata, ', '), strjoin(frameNames, ', ')));
            out(['    values: median / p95 / max of the algorithmic error in κ·eps units, then the median end-to-end error ', ...
                'in eps;']);
            out(['    decisions: right/total; consistency: bit mismatches; w wrong, s structural, m missing throw, t ', ...
                'unexpected throw,']);
            out(['    a ambiguous, o oracle failure. Paired: X>Y means X is more accurate (sign test p < ', ...
                sprintf('%s), X≈Y no significant difference.', nuga.validations.AccuracyEvaluatorBase.floatRepr(obj.Significance))]);
            if obj.GenerationFailures > 0
                out(sprintf('    %d trials skipped because the problem generator failed.', obj.GenerationFailures));
            end
            out('');
            header = sprintf('%-*s', nameWidth, 'Operation');
            sub = sprintf('%-*s', nameWidth, '');
            for c = 1:numel(contestants)
                header = [header, sprintf('| %-*s', cellWidth - 2, contestants{c}.Name)]; %#ok<AGROW>
                sub = [sub, sprintf('| %-*s', cellWidth - 2, '    med     p95     max     e2e  fails')]; %#ok<AGROW>
            end
            out([header, '| Paired']);
            out(sub);

            wins = zeros(1, numel(contestants));
            losses = zeros(1, numel(contestants));
            defects = {};
            group = [];
            for o = 1:numel(catalog)
                operation = catalog{o};
                if isempty(group) || ~strcmp(operation.Group, group)
                    group = operation.Group;
                    out(['-- ', group]);
                end
                rowSets = {{'', []}};
                if obj.PrintStrata
                    for si = 1:numel(strata)
                        rowSets{end + 1} = {sprintf('  [%s]', strata{si}), si - 1}; %#ok<AGROW>
                    end
                end
                for rs = 1:numel(rowSets)
                    label = rowSets{rs}{1};
                    stratumFilter = rowSets{rs}{2};
                    if isempty(label)
                        line = sprintf('%-*s', nameWidth, operation.Name);
                    else
                        line = sprintf('%-*s', nameWidth, label);
                    end
                    for c = 1:numel(contestants)
                        recs = obj.Records{o, c};
                        if ~isempty(stratumFilter) && ~isempty(recs)
                            recs = recs([recs.Stratum] == stratumFilter);
                        end
                        summary = nuga.validations.AccuracyEvaluatorBase.summarize(recs);
                        line = [line, sprintf('| %-*s', cellWidth - 2, ...
                            nuga.validations.AccuracyEvaluatorBase.contestantCell(operation, summary))]; %#ok<AGROW>
                        if isempty(label) && summary.Count > 0 && (summary.Failures > 0 ...
                                || (operation.Kind == nuga.validations.OperationKind.VALUE ...
                                && summary.NormalizedP95 > obj.DefectThreshold) ...
                                || (operation.Kind == nuga.validations.OperationKind.CONSISTENCY ...
                                && summary.NormalizedMax > 0))
                            defects{end + 1} = sprintf('%s / %s: %s (replay: replayTrial("%s", %d))', operation.Name, ...
                                contestants{c}.Name, summary.WorstDetail, operation.Name, summary.WorstTrial); %#ok<AGROW>
                        end
                    end
                    if isempty(label)
                        verdicts = {};
                        for a = 1:numel(contestants)
                            for b = a + 1:numel(contestants)
                                [wa, wb, p] = obj.paired(obj.Records{o, a}, obj.Records{o, b});
                                na = contestants{a}.ShortName;
                                nb = contestants{b}.ShortName;
                                if p < obj.Significance
                                    if wa > wb
                                        winner = a; loser = b; w = wa; l = wb;
                                    else
                                        winner = b; loser = a; w = wb; l = wa;
                                    end
                                    wins(winner) = wins(winner) + 1;
                                    losses(loser) = losses(loser) + 1;
                                    verdicts{end + 1} = sprintf('%s>%s %d%%', contestants{winner}.ShortName, ...
                                        contestants{loser}.ShortName, floor(100 * w / (w + l))); %#ok<AGROW>
                                else
                                    verdicts{end + 1} = sprintf('%s≈%s', na, nb); %#ok<AGROW>
                                end
                            end
                        end
                        line = [line, '| ', strjoin(verdicts, '  ')]; %#ok<AGROW>
                    end
                    out(line);
                end
            end
            out('');
            out('Summary of significant paired results (operations won / lost):');
            for c = 1:numel(contestants)
                out(sprintf('    %-10s won %3d  lost %3d', contestants{c}.Name, wins(c), losses(c)));
            end
            out('');
            if isempty(defects)
                out(sprintf('No defect candidates (no failures, p95 ≤ %s κ·eps, no bit mismatches).', fmt(obj.DefectThreshold)));
            else
                out(sprintf('Defect candidates (failures, p95 > %s κ·eps, or bit mismatches):', fmt(obj.DefectThreshold)));
                for d = 1:numel(defects)
                    out(['    ', defects{d}]);
                end
            end
            out('');
        end

        function writeCsv(obj, path)
            %WRITECSV Append one row per operation, contestant and stratum ('all' first) to the CSV file path.
            %   Writes the header when the file does not exist; rows end with CR LF (Python's csv).
            writeHeader = ~isfile(path);
            catalog = obj.Catalog;
            contestants = obj.Contestants;
            strata = obj.Strata;
            fid = fopen(path, 'a', 'n', 'UTF-8');
            if fid < 0
                error('nuga:OSError', 'cannot open %s', path);
            end
            closer = onCleanup(@() fclose(fid));
            num = @(x) nuga.validations.AccuracyEvaluatorBase.csvNumber(x);
            if writeHeader
                nuga.validations.AccuracyEvaluatorBase.csvRow(fid, {'evaluator', 'configuration', 'dimensions', ...
                    'operation', 'group', 'kind', 'contestant', 'stratum', 'count', 'accurate', 'ambiguous', 'wrong', ...
                    'structural', 'missing_throw', 'unexpected_throw', 'correct_throw', 'oracle_failure', ...
                    'normalized_median', 'normalized_p95', 'normalized_max', 'algorithmic_median', ...
                    'end_to_end_median', 'floor_median', 'kappa_median', 'worst_trial'});
            end
            for o = 1:numel(catalog)
                op = catalog{o};
                for c = 1:numel(contestants)
                    for s = -1:numel(strata) - 1
                        recs = obj.Records{o, c};
                        if s >= 0 && ~isempty(recs)
                            recs = recs([recs.Stratum] == s);
                        end
                        summary = nuga.validations.AccuracyEvaluatorBase.summarize(recs);
                        if s < 0
                            stratumName = 'all';
                        else
                            stratumName = strata{s + 1};
                        end
                        nuga.validations.AccuracyEvaluatorBase.csvRow(fid, {obj.Title, obj.ConfigurationName, ...
                            sprintf('%d', obj.Dimensions), op.Name, op.Group, op.Kind.Value, contestants{c}.Name, ...
                            stratumName, sprintf('%d', summary.Count), sprintf('%d', summary.Accurate), ...
                            sprintf('%d', summary.Ambiguous), sprintf('%d', summary.Wrong), ...
                            sprintf('%d', summary.Structural), sprintf('%d', summary.MissingThrow), ...
                            sprintf('%d', summary.UnexpectedThrow), sprintf('%d', summary.CorrectThrow), ...
                            sprintf('%d', summary.OracleFailure), num(summary.NormalizedMedian), ...
                            num(summary.NormalizedP95), num(summary.NormalizedMax), num(summary.AlgorithmicMedian), ...
                            num(summary.EndToEndMedian), num(summary.FloorMedian), num(summary.KappaMedian), ...
                            sprintf('%d', summary.WorstTrial)});
                    end
                end
            end
            delete(closer);
        end
    end

    % ================================================================ derived-class hooks
    methods (Hidden)
        function c = contestantsImpl(obj) %#ok<MANU,STOUT>
            %CONTESTANTSIMPL Cell of nuga.validations.Contestant (Python contestants).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function f = homeFramesImpl(obj) %#ok<MANU,STOUT>
            %HOMEFRAMESIMPL Cell of nuga.validations.OracleFrame (Python home_frames).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function s = strataImpl(obj) %#ok<MANU,STOUT>
            %STRATAIMPL Cellstr of stratum names (Python strata).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function c = catalogImpl(obj) %#ok<MANU,STOUT>
            %CATALOGIMPL Cell of nuga.validations.Operation (Python catalog).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function t = coveredApiTypesImpl(obj) %#ok<MANU>
            %COVEREDAPITYPESIMPL Cellstr of the class names whose API the catalog covers (default none).
            t = {};
        end

        % ------------------------------------------------------------ trial machinery

        function [stratum, home, frame] = trialLayout(obj, trial)
            %TRIALLAYOUT 0-based stratum and home-frame codes of a trial, and the home frame.
            strata = obj.Strata;
            frames = obj.HomeFrames;
            stratum = mod(trial, numel(strata));
            home = mod(floor(trial / numel(strata)), numel(frames));
            frame = frames{home + 1};
        end

        function result = prepareTrial(obj, trial)
            %PREPARETRIAL Cell of frameTrial structs, one per contestant frame; [] when the generator fails.
            [stratum, ~, homeFrame] = obj.trialLayout(trial);
            seed = obj.trialSeed(trial);
            try
                homeInput = obj.generate(nuga.validations.CsRandom(seed), homeFrame, stratum);
            catch
                result = [];
                return;
            end
            homeProblem = obj.toProblem(homeInput, homeFrame);
            frames = {};
            contestants = obj.Contestants;
            for c = 1:numel(contestants)
                if nuga.validations.AccuracyEvaluatorBase.frameIndex(frames, contestants{c}.Frame) == 0
                    frames{end + 1} = contestants{c}.Frame; %#ok<AGROW>
                end
            end
            result = cell(1, numel(frames));
            for f = 1:numel(frames)
                frame = frames{f};
                endToEnd = obj.transport(homeProblem, homeFrame, frame);
                inp = obj.round(endToEnd);
                algorithmic = obj.toProblem(inp, frame);
                perturbed = cell(1, obj.PerturbationCount);
                for j = 1:obj.PerturbationCount
                    perturbed{j} = obj.perturb(algorithmic, nuga.validations.CsRandom( ...
                        nuga.validations.AccuracyEvaluatorBase.mixSeed(seed, f - 1, j - 1)), obj.PerturbationSize);
                end
                result{f} = nuga.validations.AccuracyEvaluatorBase.frameTrial(frame, inp, algorithmic, endToEnd, perturbed);
            end
        end

        function truth = computeTruth(obj, operation, frameTrial)
            %COMPUTETRUTH The frameTruth struct of an operation: truths, kappa (perturbation estimate) and floor.
            truth = nuga.validations.AccuracyEvaluatorBase.frameTruth();
            try
                truth.Algorithmic = operation.Oracle(frameTrial.Algorithmic);
                if isempty(truth.Algorithmic)
                    return;
                end
                truth.EndToEnd = operation.Oracle(frameTrial.EndToEnd);
                if operation.Kind ~= nuga.validations.OperationKind.CONSISTENCY ...
                        && ~isa(truth.Algorithmic, 'nuga.validations.UndefinedValue')
                    kappa = 0.0;
                    for k = 1:numel(frameTrial.Perturbed)
                        try
                            p = operation.Oracle(frameTrial.Perturbed{k});
                        catch
                            continue;
                        end
                        if isempty(p) || isa(p, 'nuga.validations.UndefinedValue')
                            continue;
                        end
                        d = truth.Algorithmic.distance(p);
                        if isfinite(d)
                            kappa = max(kappa, d / obj.PerturbationSize);
                        end
                    end
                    if isa(truth.Algorithmic, 'nuga.validations.ResidualValue')
                        truth.Kappa = max(kappa, truth.Algorithmic.Kappa);
                    else
                        truth.Kappa = max(kappa, 1.0);
                    end
                    if ~isempty(truth.EndToEnd) && ~isa(truth.EndToEnd, 'nuga.validations.UndefinedValue')
                        truth.Floor = truth.EndToEnd.distance(truth.Algorithmic);
                    end
                end
            catch e
                truth.Failed = true;
                truth.FailureMessage = nuga.validations.Harness.exceptionText(e);
            end
        end

        function [record, actual, thrown] = scoreContestant(obj, operation, contestant, frameTrial, truth, trial, ...
                stratum, home)
            %SCORECONTESTANT Run the contestant on the trial and score it: [TrialRecord, actual value, MException or []].
            epsilon = nuga.validations.AccuracyEvaluatorBase.EPS;
            make = @(outcome, alg, e2e, normalized, detail) nuga.validations.TrialRecord(trial, stratum, home, ...
                outcome, alg, e2e, truth.Floor, truth.Kappa, normalized, detail);
            actual = [];
            thrown = [];
            if truth.Failed
                record = make(nuga.validations.Outcome.ORACLE_FAILURE, NaN, NaN, NaN, truth.FailureMessage);
                return;
            end
            try
                actual = operation.Invoke(contestant, frameTrial.Input);
            catch e
                thrown = e;
            end
            truthValue = truth.Algorithmic;
            isUndefined = isa(truthValue, 'nuga.validations.UndefinedValue');
            domainAmbiguous = truthValue.DomainAmbiguous || (isUndefined && truthValue.Ambiguous);

            if ~isempty(thrown)
                if isUndefined
                    record = make(nuga.validations.Outcome.CORRECT_THROW, NaN, NaN, NaN, []);
                elseif domainAmbiguous
                    record = make(nuga.validations.Outcome.AMBIGUOUS, NaN, NaN, NaN, ...
                        nuga.validations.Harness.exceptionText(thrown));
                else
                    record = make(nuga.validations.Outcome.UNEXPECTED_THROW, NaN, NaN, NaN, ...
                        nuga.validations.Harness.exceptionText(thrown));
                end
                return;
            end
            if isUndefined
                if domainAmbiguous
                    record = make(nuga.validations.Outcome.AMBIGUOUS, NaN, NaN, NaN, truthValue.Reason);
                else
                    record = make(nuga.validations.Outcome.MISSING_THROW, NaN, NaN, NaN, truthValue.Reason);
                end
                return;
            end

            score = truthValue.compare(actual);

            if isa(truthValue, 'nuga.validations.DecisionValue')
                if score.Error == 0.0
                    record = make(nuga.validations.Outcome.ACCURATE, 0.0, 0.0, 0.0, []);
                    return;
                end
                band = obj.AmbiguityFactor * truth.Kappa * epsilon ...
                    * max([abs(truthValue.Quantity), abs(truthValue.Threshold), 1e-300]);
                ambiguous = truthValue.Ambiguous || ~(abs(truthValue.Quantity - truthValue.Threshold) > band);
                if ambiguous
                    record = make(nuga.validations.Outcome.AMBIGUOUS, 1.0, NaN, NaN, score.Structural);
                else
                    record = make(nuga.validations.Outcome.WRONG_DECISION, 1.0, NaN, NaN, score.Structural);
                end
                return;
            end

            if ~isempty(score.Structural)
                if score.Ambiguous
                    record = make(nuga.validations.Outcome.AMBIGUOUS, NaN, NaN, NaN, score.Structural);
                else
                    record = make(nuga.validations.Outcome.STRUCTURAL, NaN, NaN, NaN, score.Structural);
                end
                return;
            end

            if ~isempty(truth.EndToEnd) && ~isa(truth.EndToEnd, 'nuga.validations.UndefinedValue')
                endToEnd = truth.EndToEnd.compare(actual).Error;
            else
                endToEnd = NaN;
            end
            if operation.Kind == nuga.validations.OperationKind.CONSISTENCY
                normalized = score.Error;
            else
                normalized = score.Error / (truth.Kappa * epsilon);
            end
            record = make(nuga.validations.Outcome.ACCURATE, score.Error, endToEnd, normalized, []);
        end

        function result = scoreConsensus(obj, operation, frames, trial, stratum, home)
            %SCORECONSENSUS Records of a CONSENSUS operation (cell, [] where it does not apply).
            contestants = obj.Contestants;
            count = numel(contestants);
            result = cell(1, count);
            outputs = cell(1, count);
            errors = cell(1, count);
            applies = false(1, count);
            for c = 1:count
                frameTrial = frames{nuga.validations.AccuracyEvaluatorBase.frameTrialIndex(frames, contestants{c}.Frame)};
                try
                    applies(c) = ~isempty(operation.Oracle(frameTrial.Algorithmic));
                catch
                    applies(c) = false;
                end
                if ~applies(c)
                    continue;
                end
                try
                    outputs{c} = operation.Invoke(contestants{c}, frameTrial.Input);
                catch e
                    errors{c} = nuga.validations.Harness.exceptionText(e);
                end
            end
            make = @(outcome, err, detail) nuga.validations.TrialRecord(trial, stratum, home, outcome, err, NaN, NaN, ...
                1.0, err, detail);
            for c = 1:count
                if ~applies(c)
                    continue;
                end
                if ~isempty(errors{c})
                    result{c} = make(nuga.validations.Outcome.UNEXPECTED_THROW, NaN, errors{c});
                    continue;
                end
                group = [];
                for d = 1:count
                    if applies(d) && (operation.ConsensusAcrossFrames || contestants{d}.Frame == contestants{c}.Frame)
                        group(end + 1) = d; %#ok<AGROW>
                    end
                end
                if numel(group) == 1
                    result{c} = make(nuga.validations.Outcome.ACCURATE, 0.0, []);
                    continue;
                end
                agree = 0;
                disagree = 0;
                for d = group
                    if d == c
                        continue;
                    end
                    if isempty(outputs{d})
                        disagree = disagree + 1;
                        continue;
                    end
                    if outputs{d}.compare(outputs{c}).Error == 0.0
                        agree = agree + 1;
                    else
                        disagree = disagree + 1;
                    end
                end
                if 2 * (agree + 1) > numel(group)
                    result{c} = make(nuga.validations.Outcome.ACCURATE, 0.0, []);
                elseif 2 * disagree > numel(group)
                    result{c} = make(nuga.validations.Outcome.STRUCTURAL, 1.0, ...
                        'disagrees with the majority of the other implementations');
                else
                    result{c} = make(nuga.validations.Outcome.AMBIGUOUS, NaN, 'implementations split evenly');
                end
            end
        end

        function [winsA, winsB, p] = paired(obj, a, b)
            %PAIRED Paired wins of record lists a and b (TrialRecord arrays) and the sign-test p-value.
            winsA = 0;
            winsB = 0;
            okSet = [nuga.validations.Outcome.ACCURATE, nuga.validations.Outcome.CORRECT_THROW];
            fails = nuga.validations.AccuracyEvaluatorBase.FAILURES;
            accurate = nuga.validations.Outcome.ACCURATE;
            if isempty(b)
                bTrials = [];
            else
                bTrials = [b.Trial];
            end
            for k = 1:numel(a)
                ra = a(k);
                idx = find(bTrials == ra.Trial, 1, 'last');   % Python dict: the last record of a trial wins
                if isempty(idx)
                    continue;
                end
                rb = b(idx);
                okA = any(ra.Outcome == okSet);
                okB = any(rb.Outcome == okSet);
                failA = any(ra.Outcome == fails);
                failB = any(rb.Outcome == fails);
                if okA && failB
                    winsA = winsA + 1;
                    continue;
                end
                if okB && failA
                    winsB = winsB + 1;
                    continue;
                end
                if ra.Outcome ~= accurate || rb.Outcome ~= accurate
                    continue;
                end
                ea = ra.Normalized;
                eb = rb.Normalized;
                if ~isfinite(ea) || ~isfinite(eb)
                    continue;
                end
                if abs(ea - eb) <= max(obj.TieRelative * max(ea, eb), obj.TieAbsolute)
                    continue;
                end
                if ea < eb
                    winsA = winsA + 1;
                else
                    winsB = winsB + 1;
                end
            end
            p = nuga.validations.AccuracyEvaluatorBase.signTestP(winsA, winsB);
        end
    end

    % ================================================================ module functions
    methods (Static)
        function s = mixSeed(varargin)
            %MIXSEED Deterministic seed mixer (same bit operations as the C# MixSeed); a double in [0, 2^31).
            C = uint64(0x9E3779B97F4A7C15);
            state = C;
            for k = 1:numel(varargin)
                v = double(varargin{k});
                v32 = uint64(mod(v, 2 ^ 32));
                t = nuga.validations.AccuracyEvaluatorBase.add64(v32, C);
                t = nuga.validations.AccuracyEvaluatorBase.add64(t, bitshift(state, 6));
                t = nuga.validations.AccuracyEvaluatorBase.add64(t, bitshift(state, -2));
                state = bitxor(state, t);
                state = nuga.validations.AccuracyEvaluatorBase.splitmix(state);
            end
            s = double(bitand(state, uint64(0x7FFFFFFF)));
        end

        function s = fmt(x)
            %FMT C# Fmt: '-' for NaN or [], 'inf', '0', '0.0e0' style for |x| >= 1e4 or < 1e-2, otherwise '0.##'.
            %   As in Python, -Inf raises (nuga:ValueError, the failed unpacking of '-inf'.split('e')).
            if isempty(x) || isnan(x)
                s = '-';
                return;
            end
            if x == Inf
                s = 'inf';
                return;
            end
            if x == 0.0
                s = '0';
                return;
            end
            a = abs(x);
            if a >= 1e4 || a < 1e-2
                if isinf(x)
                    error('nuga:ValueError', 'not enough values to unpack (expected 2, got 1)');
                end
                t = sprintf('%.1e', x);
                k = find(t == 'e', 1);
                s = sprintf('%se%d', t(1:k - 1), str2double(t(k + 1:end)));
                return;
            end
            s = sprintf('%.2f', x);
            s = regexprep(s, '0+$', '');
            s = regexprep(s, '\.$', '');
        end

        function out = runOracleBenchmarks(className, trials, seed, minDimensions, maxDimensions, csvPath, out)
            %RUNORACLEBENCHMARKS Run an oracle evaluator over its configuration list (run_full_benchmarks pattern).
            %   evaluators = runOracleBenchmarks(className, trials, seed, minDimensions,
            %   maxDimensions, csvPath = [], out = print): for every (Name, Space) of
            %   feval([className '.getSpaces'], minDimensions, maxDimensions), builds
            %   feval(className, space, name, trials, seed), sets CsvPath and Out, prints the
            %   API coverage once (first evaluator) and runs it. Returns the cell of evaluators.
            if nargin < 6
                csvPath = [];
            end
            if nargin < 7 || isempty(out)
                out = @(s) fprintf('%s\n', s);
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            configs = feval([className, '.getSpaces'], minDimensions, maxDimensions);
            evaluators = cell(1, numel(configs));
            for k = 1:numel(configs)
                e = feval(className, configs(k).Space, configs(k).Name, trials, seed);
                e.CsvPath = csvPath;
                e.Out = out;
                if k == 1
                    e.printCoverage();
                end
                e.run();
                evaluators{k} = e;
            end
            out = evaluators;
        end

        function bad = oracleCli(className, cliName, varargin)
            %ORACLECLI The command-line run of an oracle (python -m nuga.validations <cliName> ...).
            %   bad = oracleCli(className, cliName, 'Trials', 1000, 'Seed', 42, 'Min', 2, 'Max', 8)
            %   runs runOracleBenchmarks with the CLI defaults shown, prints
            %   '<cliName>: <bad> unexpected failures' and returns bad, the number of
            %   (operation, contestant) pairs with failures over all configurations (the CLI exit
            %   status is bad > 0).
            p = inputParser;
            p.addParameter('Trials', 1000);
            p.addParameter('Seed', 42);
            p.addParameter('Min', 2);
            p.addParameter('Max', 8);
            p.addParameter('Out', []);
            p.parse(varargin{:});
            a = p.Results;
            evaluators = nuga.validations.AccuracyEvaluatorBase.runOracleBenchmarks(className, a.Trials, a.Seed, ...
                a.Min, a.Max, [], a.Out);
            bad = 0;
            for k = 1:numel(evaluators)
                bad = bad + numel(evaluators{k}.failures());
            end
            if isempty(a.Out)
                fprintf('%s: %d unexpected failures\n', cliName, bad);
            else
                a.Out(sprintf('%s: %d unexpected failures', cliName, bad));
            end
        end
    end

    methods (Static, Hidden)
        function t = frameTrial(frame, input, algorithmic, endToEnd, perturbed)
            %FRAMETRIAL Struct of one frame of a trial (Python _FrameTrial): Frame, Input, Algorithmic, EndToEnd, Perturbed.
            t = struct('Frame', frame, 'Input', input, 'Algorithmic', algorithmic, 'EndToEnd', endToEnd);
            t.Perturbed = perturbed;
        end

        function t = frameTruth()
            %FRAMETRUTH Struct of the truths of one frame (Python _FrameTruth), with the Python defaults.
            t = struct('Algorithmic', [], 'EndToEnd', [], 'Kappa', 1.0, 'Floor', NaN, 'Failed', false, ...
                'FailureMessage', []);
        end

        function s = summary(count)
            %SUMMARY Struct of the statistics of a record list (Python _Summary) with the Python defaults.
            if nargin < 1
                count = 0;
            end
            s = struct('Count', count, 'Accurate', 0, 'Ambiguous', 0, 'Wrong', 0, 'Structural', 0, ...
                'MissingThrow', 0, 'UnexpectedThrow', 0, 'CorrectThrow', 0, 'OracleFailure', 0, ...
                'NormalizedMedian', NaN, 'NormalizedP95', NaN, 'NormalizedMax', NaN, 'AlgorithmicMedian', NaN, ...
                'EndToEndMedian', NaN, 'FloorMedian', NaN, 'KappaMedian', NaN, 'WorstTrial', -1, ...
                'WorstDetail', [], 'Failures', 0);
        end

        function s = summarize(records)
            %SUMMARIZE Summary struct of a TrialRecord array (Failures = wrong + structural + missing + unexpected).
            s = nuga.validations.AccuracyEvaluatorBase.summary(numel(records));
            if isempty(records)
                return;
            end
            outcomes = [records.Outcome];
            s.Accurate = sum(outcomes == nuga.validations.Outcome.ACCURATE);
            s.Ambiguous = sum(outcomes == nuga.validations.Outcome.AMBIGUOUS);
            s.Wrong = sum(outcomes == nuga.validations.Outcome.WRONG_DECISION);
            s.Structural = sum(outcomes == nuga.validations.Outcome.STRUCTURAL);
            s.MissingThrow = sum(outcomes == nuga.validations.Outcome.MISSING_THROW);
            s.UnexpectedThrow = sum(outcomes == nuga.validations.Outcome.UNEXPECTED_THROW);
            s.CorrectThrow = sum(outcomes == nuga.validations.Outcome.CORRECT_THROW);
            s.OracleFailure = sum(outcomes == nuga.validations.Outcome.ORACLE_FAILURE);
            s.Failures = s.Wrong + s.Structural + s.MissingThrow + s.UnexpectedThrow;

            normalizedAll = [records.Normalized];
            accurate = records(outcomes == nuga.validations.Outcome.ACCURATE & isfinite(normalizedAll));
            q = @nuga.validations.AccuracyEvaluatorBase.quantile;
            if ~isempty(accurate)
                normalized = sort([accurate.Normalized]);
                s.NormalizedMedian = q(normalized, 0.5);
                s.NormalizedP95 = q(normalized, 0.95);
                s.NormalizedMax = normalized(end);
                s.AlgorithmicMedian = q(sort([accurate.Algorithmic]), 0.5);
                s.KappaMedian = q(sort([accurate.Kappa]), 0.5);
                e2e = [accurate.EndToEnd];
                e2e = sort(e2e(isfinite(e2e)));
                if ~isempty(e2e)
                    s.EndToEndMedian = q(e2e, 0.5);
                end
                fl = [accurate.Floor];
                fl = sort(fl(isfinite(fl)));
                if ~isempty(fl)
                    s.FloorMedian = q(fl, 0.5);
                end
            end
            fails = nuga.validations.AccuracyEvaluatorBase.FAILURES;
            for k = 1:numel(records)
                r = records(k);
                if any(r.Outcome == fails)
                    s.WorstTrial = r.Trial;
                    if isempty(r.Detail)
                        detail = 'None';
                    else
                        detail = r.Detail;
                    end
                    s.WorstDetail = sprintf('%s: %s', r.Outcome.Value, detail);
                    break;
                end
            end
            if s.WorstTrial < 0 && ~isempty(accurate)
                [~, i] = max([accurate.Normalized]);
                s.WorstTrial = accurate(i).Trial;
                s.WorstDetail = sprintf('normalised error %s', ...
                    nuga.validations.AccuracyEvaluatorBase.fmt(accurate(i).Normalized));
            end
        end

        function v = quantile(sortedValues, q)
            %QUANTILE sortedValues(round_half_even(q * (n - 1)) + 1), NaN for an empty list (Python _quantile).
            if isempty(sortedValues)
                v = NaN;
                return;
            end
            x = q * (numel(sortedValues) - 1);
            f = floor(x);
            d = x - f;
            if d > 0.5 || (d == 0.5 && mod(f, 2) == 1)
                f = f + 1;
            end
            v = sortedValues(f + 1);
        end

        function p = signTestP(a, b)
            %SIGNTESTP Two-sided sign-test p-value of a wins against b (Python _sign_test_p).
            n = a + b;
            if n == 0
                p = 1.0;
                return;
            end
            k = min(a, b);
            logTerm = -n * log(2.0);
            logSum = logTerm;
            for i = 0:k - 1
                logTerm = logTerm + log((n - i) / (i + 1));
                hi = max(logSum, logTerm);
                logSum = hi + log(exp(logSum - hi) + exp(logTerm - hi));
            end
            p = min(1.0, 2.0 * exp(logSum));
        end

        function x = wrapInt32(x)
            %WRAPINT32 x reduced to a signed 32-bit integer (Python _int32), as a double.
            x = mod(x, 2 ^ 32);
            if x >= 2 ^ 31
                x = x - 2 ^ 32;
            end
        end

        function h = stringHash(s)
            %STRINGHASH h = 17; h = int32(h*31 + code) per character (Python _string_hash).
            h = 17;
            codes = double(char(s));
            for k = 1:numel(codes)
                h = nuga.validations.AccuracyEvaluatorBase.wrapInt32(h * 31 + codes(k));
            end
        end

        function s = snake(name)
            %SNAKE CamelCase -> snake_case (Python _snake).
            s = regexprep(name, '(?<=[a-z0-9])([A-Z])', '_$1');
            s = regexprep(s, '(?<=[A-Z])([A-Z][a-z])', '_$1');
            s = regexprep(s, 'La_Te_X$', 'LaTeX');      % keep the TeX name together
            s = lower(s);
        end

        function z = splitmix(z)
            %SPLITMIX One SplitMix64 step on a uint64 (Python _splitmix).
            add = @nuga.validations.AccuracyEvaluatorBase.add64;
            mul = @nuga.validations.AccuracyEvaluatorBase.mul64;
            z = add(z, uint64(0x9E3779B97F4A7C15));
            z = mul(bitxor(z, bitshift(z, -30)), uint64(0xBF58476D1CE4E5B9));
            z = mul(bitxor(z, bitshift(z, -27)), uint64(0x94D049BB133111EB));
            z = bitxor(z, bitshift(z, -31));
        end

        function r = add64(a, b)
            %ADD64 (a + b) mod 2^64 for uint64 a, b (MATLAB integer arithmetic saturates).
            mask = uint64(4294967295);
            lo = bitand(a, mask) + bitand(b, mask);
            hi = bitshift(a, -32) + bitshift(b, -32) + bitshift(lo, -32);
            r = bitor(bitshift(bitand(hi, mask), 32), bitand(lo, mask));
        end

        function r = mul64(a, b)
            %MUL64 (a * b) mod 2^64 for uint64 a, b, from 32-bit halves.
            mask = uint64(4294967295);
            aL = bitand(a, mask);
            aH = bitshift(a, -32);
            bL = bitand(b, mask);
            bH = bitshift(b, -32);
            lo = nuga.validations.AccuracyEvaluatorBase.mul32(aL, bL);
            cross = bitand(nuga.validations.AccuracyEvaluatorBase.mul32(aH, bL), mask) ...
                + bitand(nuga.validations.AccuracyEvaluatorBase.mul32(aL, bH), mask);
            cross = bitand(cross, mask);
            r = nuga.validations.AccuracyEvaluatorBase.add64(lo, bitshift(cross, 32));
        end

        function r = mul32(a, b)
            %MUL32 Exact product of two uint64 values below 2^32 (16-bit limbs, no saturation).
            mask16 = uint64(65535);
            a0 = bitand(a, mask16);
            a1 = bitshift(a, -16);
            b0 = bitand(b, mask16);
            b1 = bitshift(b, -16);
            r = nuga.validations.AccuracyEvaluatorBase.add64(a0 * b0, bitshift(a1 * b1, 32));
            mid = nuga.validations.AccuracyEvaluatorBase.add64(a0 * b1, a1 * b0);
            r = nuga.validations.AccuracyEvaluatorBase.add64(r, bitshift(mid, 16));
        end

        function f = frameIndex(frames, frame)
            %FRAMEINDEX 1-based position of frame (by identity) in the cell frames, 0 when absent.
            f = 0;
            for k = 1:numel(frames)
                if frames{k} == frame
                    f = k;
                    return;
                end
            end
        end

        function f = frameTrialIndex(frameTrials, frame)
            %FRAMETRIALINDEX 1-based position of the frameTrial struct whose Frame is frame (identity), 0 when absent.
            f = 0;
            for k = 1:numel(frameTrials)
                if frameTrials{k}.Frame == frame
                    f = k;
                    return;
                end
            end
        end

        function s = contestantCell(operation, s)
            %CONTESTANTCELL The report cell of one contestant (counts and errors by operation kind).
            fmt = @nuga.validations.AccuracyEvaluatorBase.fmt;
            epsilon = nuga.validations.AccuracyEvaluatorBase.EPS;
            parts = {};
            if s.Wrong > 0, parts{end + 1} = sprintf('%dw', s.Wrong); end
            if s.Structural > 0, parts{end + 1} = sprintf('%ds', s.Structural); end
            if s.MissingThrow > 0, parts{end + 1} = sprintf('%dm', s.MissingThrow); end
            if s.UnexpectedThrow > 0, parts{end + 1} = sprintf('%dt', s.UnexpectedThrow); end
            if s.Ambiguous > 0, parts{end + 1} = sprintf('%da', s.Ambiguous); end
            if s.OracleFailure > 0, parts{end + 1} = sprintf('%do', s.OracleFailure); end
            if isempty(parts)
                counts = 'ok';
            else
                counts = strjoin(parts, ' ');
            end
            k = operation.Kind;
            if k == nuga.validations.OperationKind.DECISION
                s = sprintf('%-26s %-12s', sprintf('right %d/%d', s.Accurate + s.CorrectThrow, s.Count), counts);
            elseif k == nuga.validations.OperationKind.CONSISTENCY
                s = sprintf('%-26s %-12s', sprintf('bits med %s max %s', fmt(s.NormalizedMedian), ...
                    fmt(s.NormalizedMax)), counts);
            elseif k == nuga.validations.OperationKind.CONSENSUS
                s = sprintf('%-26s %-12s', sprintf('agrees %d/%d', s.Accurate, s.Count), counts);
            else
                s = sprintf('%7s %7s %7s %7s %-12s', fmt(s.NormalizedMedian), fmt(s.NormalizedP95), ...
                    fmt(s.NormalizedMax), fmt(s.EndToEndMedian / epsilon), counts);
            end
        end

        function s = floatRepr(x)
            %FLOATREPR Python repr(float): shortest round-trip digits, 'nan', 'inf', '1e-05', '0.01', '3.0'.
            if isnan(x)
                s = 'nan';
                return;
            end
            if isinf(x)
                if x > 0, s = 'inf'; else, s = '-inf'; end
                return;
            end
            if x == 0
                if 1 / x < 0, s = '-0.0'; else, s = '0.0'; end
                return;
            end
            for p = 1:17
                t = sprintf('%.*e', p - 1, x);
                if str2double(t) == x
                    break;
                end
            end
            k = find(t == 'e', 1);
            mant = t(1:k - 1);
            e = str2double(t(k + 1:end));
            negative = mant(1) == '-';
            if negative
                mant = mant(2:end);
            end
            digitsText = strrep(mant, '.', '');
            if -4 <= e && e < 16
                if e >= 0
                    if numel(digitsText) <= e + 1
                        s = [digitsText, repmat('0', 1, e + 1 - numel(digitsText)), '.0'];
                    else
                        s = [digitsText(1:e + 1), '.', digitsText(e + 2:end)];
                    end
                else
                    s = ['0.', repmat('0', 1, -e - 1), digitsText];
                end
            else
                if numel(digitsText) == 1
                    m = digitsText;
                else
                    m = [digitsText(1), '.', digitsText(2:end)];
                end
                s = sprintf('%se%c%02d', m, char('+' * (e >= 0) + '-' * (e < 0)), abs(e));
            end
            if negative
                s = ['-', s];
            end
        end

        function s = csvNumber(x)
            %CSVNUMBER '' for NaN, otherwise Python repr(float(x)).
            if isnan(x)
                s = '';
            else
                s = nuga.validations.AccuracyEvaluatorBase.floatRepr(double(x));
            end
        end

        function csvRow(fid, fields)
            %CSVROW Write one CSV row (Python csv.writer: minimal quoting, CR LF).
            for k = 1:numel(fields)
                f = fields{k};
                if any(f == ',' | f == '"' | f == sprintf('\r') | f == newline)
                    f = ['"', strrep(f, '"', '""'), '"'];
                end
                fields{k} = f;
            end
            fwrite(fid, unicode2native([strjoin(fields, ','), sprintf('\r\n')], 'UTF-8'));
        end
    end
end
