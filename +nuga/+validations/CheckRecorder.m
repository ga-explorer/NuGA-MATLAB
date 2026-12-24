classdef CheckRecorder < handle
    %CHECKRECORDER Worst value of each named check for the representation currently being evaluated.
    %   Port of cross_rep_common.CheckRecorder. C# keys the checks by the source text of the
    %   reference-side lambda (CallerArgumentExpression); here every check takes an explicit
    %   label. A comparison that throws or returns NaN scores 10 for that check only (guard); an
    %   error that escapes every check scores 10 for the representation (runRepresentation).
    %
    %   k = nuga.validations.CheckRecorder();
    %   worst = nuga.validations.CrossRepCommon.worstTable();      % containers.Map char -> double
    %   total = k.runRepresentation(@(in) errorsOf(in), inputs, worst, tolerance);
    %   ... inside errorsOf: err = err + k.scalar('w.Magnitude()', @() w.magnitude(), @() o.magnitude());
    %
    %   The reference and other callables take no argument and return the value to compare (a
    %   callable that returns nothing yields []).

    properties (SetAccess = protected)
        Worst = []          % the containers.Map being filled, [] (None) outside runRepresentation
    end

    properties (Hidden, SetAccess = protected)
        TrialSum = 0.0      % sum of the values recorded in the current trial (Python _trial_sum)
    end

    methods
        function obj = CheckRecorder()
            %CHECKRECORDER A recorder with no table attached.
        end

        % -- recording ------------------------------------------------------------------------------
        function value = record(obj, check, value)
            %RECORD Keep the worst value of check in the attached table; return value.
            if isa(obj.Worst, 'containers.Map')     % Python "is not None" (isempty is true for an empty Map)
                current = 0.0;
                if isKey(obj.Worst, check)
                    current = obj.Worst(check);
                end
                if value > current                  % Python max(current, value)
                    current = value;
                end
                obj.Worst(check) = current;
                obj.TrialSum = obj.TrialSum + value;
            end
        end

        function value = guard(obj, check, comparison)
            %GUARD Record comparison(); a comparison that throws or returns NaN scores 10.
            try
                value = nuga.validations.CheckRecorder.toFloat(comparison());
                if isnan(value)
                    value = 10.0;
                end
            catch
                value = 10.0;
            end
            value = obj.record(check, value);
        end

        function total = runRepresentation(obj, errors, inputs, worst, directTolerance)
            %RUNREPRESENTATION total = errors(inputs) with the checks recorded into worst.
            %   runRepresentation(errors, inputs, worst, directTolerance = []): with directTolerance
            %   (bivector and similitude evaluators), error terms that no named check recorded are
            %   reported together as "(direct comparisons)" when they exceed it. An error escaping
            %   errors() scores 10 under "(unguarded <ErrorName>)".
            if nargin < 5
                directTolerance = [];
            end
            obj.Worst = worst;
            obj.TrialSum = 0.0;
            try
                total = nuga.validations.CheckRecorder.toFloat(errors(inputs));
                if ~isempty(directTolerance) && total - obj.TrialSum > directTolerance
                    obj.record('(direct comparisons)', total - obj.TrialSum);
                end
            catch ME
                total = obj.record(sprintf('(unguarded %s)', ...
                    nuga.validations.CrossRepCommon.exceptionTypeName(ME)), 10.0);
            end
            obj.Worst = [];
        end

        % -- check kinds ----------------------------------------------------------------------------
        function r = same(obj, check, condition)
            %SAME C# Mismatch(bool) with a recorded label; a condition that throws scores 10.
            r = obj.guard(check, @() nuga.validations.CrossRepCommon.mismatch( ...
                nuga.validations.CheckRecorder.toBool(condition())));
        end

        function r = throwAgreement(obj, check, ref, other)
            %THROWAGREEMENT 0 when both callables throw or both succeed, 1 otherwise.
            r = obj.guard(check, @() double(nuga.validations.CrossRepCommon.threw(ref) ...
                ~= nuga.validations.CrossRepCommon.threw(other)));
        end

        function r = decision(obj, check, ref, other)
            %DECISION 0 when both values are equal (isequal), 1 otherwise.
            r = obj.pair(check, ref, other, @(e, a) nuga.validations.CrossRepCommon.equalValues(e, a));
        end

        function r = scalar(obj, check, ref, other)
            %SCALAR |actual - expected| / max(1, |expected|) (0 when equal, 1 when one of them is NaN).
            r = obj.pair(check, ref, other, @nuga.validations.CheckRecorder.compareScalars);
        end

        function r = array(obj, check, ref, other, exact)
            %ARRAY Entrywise comparison: sum|a - e| / max(1, max|e|), or the number of differing entries when exact.
            %   array(check, ref, other, exact = false); a size mismatch scores 1 + the larger size.
            if nargin < 5 || isempty(exact)
                exact = false;
            end
            r = obj.pair(check, ref, other, @(e, a) nuga.validations.CheckRecorder.compareArrays(e, a, exact));
        end

        function r = bits(obj, check, ref, other)
            %BITS Number of differing entries (bitMismatches).
            r = obj.pair(check, ref, other, @(e, a) nuga.validations.CrossRepCommon.bitMismatches(a, e));
        end

        function r = dictionaryBits(obj, check, ref, other)
            %DICTIONARYBITS Number of keys whose values differ (a missing key counts as 0).
            %   The values are blade-term dictionaries: struct arrays (Indices, Value) or containers.Map.
            r = obj.pair(check, ref, other, @nuga.validations.CheckRecorder.compareDictionaries);
        end

        function r = subspace(obj, check, ref, other, c, orientation, unoriented)
            %SUBSPACE subspaceMismatch of the two blades in reference coordinates.
            %   subspace(check, ref, other, c, orientation = 1, unoriented = false)
            if nargin < 6 || isempty(orientation), orientation = 1.0; end
            if nargin < 7 || isempty(unoriented), unoriented = false; end
            r = obj.pair(check, ref, other, @(e, a) nuga.validations.CrossRepCommon.subspaceMismatch( ...
                a, e, c, orientation, unoriented));
        end

        function r = rawSubspace(obj, check, ref, other)
            %RAWSUBSPACE rawSubspaceBitMismatches of the two blades.
            r = obj.pair(check, ref, other, @(e, a) nuga.validations.CrossRepCommon.rawSubspaceBitMismatches(a, e));
        end

        function r = vector(obj, check, ref, other, c, orientation, signless)
            %VECTOR relativeDeviation of c.toWitt(actual)*orientation from expected (up to sign when signless).
            %   vector(check, ref, other, c, orientation = 1, signless = false)
            if nargin < 6 || isempty(orientation), orientation = 1.0; end
            if nargin < 7 || isempty(signless), signless = false; end
            r = obj.pair(check, ref, other, @compare);

            function d = compare(expected, actual)
                %COMPARE Distance between the expected and the actual result.
                transported = c.toWitt(actual) * orientation;
                if signless
                    d = min(nuga.validations.CrossRepCommon.relativeDeviation(transported, expected), ...
                        nuga.validations.CrossRepCommon.relativeDeviation(-transported, expected));
                else
                    d = nuga.validations.CrossRepCommon.relativeDeviation(transported, expected);
                end
            end
        end

        function r = matrix(obj, check, ref, other, c, congruence)
            %MATRIX relativeDeviation of the transported matrix (congruence H*A*H' or columns H*A) from expected.
            r = obj.pair(check, ref, other, @compare);

            function d = compare(expected, actual)
                %COMPARE Distance between the expected and the actual result.
                if congruence
                    transported = c.operatorToWitt(actual);
                else
                    transported = c.columnsToWitt(actual);
                end
                d = nuga.validations.CrossRepCommon.relativeDeviation(transported, expected);
            end
        end

        function r = plain(obj, check, ref, other)
            %PLAIN Frame-invariant vectors and matrices (C# PlainVectorError / PlainMatrixError).
            r = obj.pair(check, ref, other, @(e, a) nuga.validations.CrossRepCommon.relativeDeviation(a, e));
        end
    end

    methods (Hidden)
        function r = pair(obj, check, ref, other, compare)
            %PAIR Guarded comparison of ref() and other(): 0 when both throw, 1 when only one does,
            %   compare(expected, actual) otherwise (Python _pair).
            r = obj.guard(check, @comparison);

            function d = comparison()
                %COMPARISON Compare the results of two representations, or their errors when both raise.
                [refThrew, expected] = nuga.validations.CrossRepCommon.attempt(ref);
                [otherThrew, actual] = nuga.validations.CrossRepCommon.attempt(other);
                if refThrew || otherThrew
                    d = double(refThrew ~= otherThrew);
                    return;
                end
                d = compare(expected, actual);
            end
        end
    end

    methods (Static, Hidden)
        function x = toFloat(v)
            %TOFLOAT Python float(v): a numeric or logical value with one element.
            if numel(v) ~= 1 || ~(isnumeric(v) || islogical(v))
                error('nuga:TypeError', 'float() argument must be a real number');
            end
            x = double(v);
        end

        function tf = toBool(v)
            %TOBOOL Python bool(v): [] is false; an array with more than one element is ambiguous.
            if isempty(v)
                tf = false;
            elseif numel(v) > 1
                error('nuga:ValueError', ['The truth value of an array with more than one element ' ...
                    'is ambiguous. Use a.any() or a.all()']);
            else
                tf = logical(v);
            end
        end

        function d = compareScalars(expected, actual)
            %COMPARESCALARS The scalar check's comparison.
            expected = nuga.validations.CheckRecorder.toFloat(expected);
            actual = nuga.validations.CheckRecorder.toFloat(actual);
            if expected == actual
                d = 0.0;
            elseif isnan(expected) || isnan(actual)
                d = 1.0;
            else
                d = abs(actual - expected) / max(1.0, abs(expected));
            end
        end

        function d = compareArrays(expected, actual, exact)
            %COMPAREARRAYS The array check's comparison.
            expected = double(expected(:));
            actual = double(actual(:));
            if numel(expected) ~= numel(actual)
                d = 1.0 + max(numel(expected), numel(actual));
                return;
            end
            if exact
                d = double(nnz(expected ~= actual));
                return;
            end
            if ~isempty(expected)
                scale = max(1.0, max(abs(expected)));
            else
                scale = 1.0;
            end
            d = sum(abs(actual - expected)) / scale;
        end

        function d = compareDictionaries(expected, actual)
            %COMPAREDICTIONARIES Number of keys of either dictionary whose values differ (missing = 0).
            e = nuga.validations.CheckRecorder.toMap(expected);
            a = nuga.validations.CheckRecorder.toMap(actual);
            keys = union(e.keys(), a.keys());
            d = 0.0;
            for k = 1:numel(keys)
                ev = 0.0;
                av = 0.0;
                if isKey(e, keys{k}), ev = e(keys{k}); end
                if isKey(a, keys{k}), av = a(keys{k}); end
                if ev ~= av
                    d = d + 1.0;
                end
            end
        end

        function m = toMap(d)
            %TOMAP A blade-term dictionary (struct array Indices/Value, or containers.Map) as a containers.Map.
            if isa(d, 'containers.Map')
                m = d;
                return;
            end
            m = containers.Map('KeyType', 'char', 'ValueType', 'double');
            for k = 1:numel(d)
                m(mat2str(double(d(k).Indices))) = double(d(k).Value);
            end
        end
    end
end
