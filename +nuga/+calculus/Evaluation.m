classdef Evaluation
    %EVALUATION The result of a function whose arguments carry derivatives in the variables of one operator.
    %   Evaluation(f, truncation, values, terms) calls f with the jets of nuga.calculus.MultivectorJet.nested.
    %
    %   The function may contain the variable of an outer derivative. Its derivatives must not mix with the new ones, so the new
    %   series always goes inside the series of the outer derivative.
    %
    %   See also nuga.calculus.Operators, nuga.calculus.Truncation.

    properties (SetAccess = private)
        Truncation          % the truncation of the arguments
        Result              % what the function returned
        HasPlainPoint       % true if the point has no derivatives of its own
    end

    methods
        function obj = Evaluation(f, truncation, values, terms)
            %EVALUATION Evaluation(f, truncation, values, terms).
            if nargin == 0, return; end
            isJet = @(x) isa(x, 'nuga.calculus.MultivectorJet');
            obj.HasPlainPoint = ~any(cellfun(isJet, values(:))) && ...
                ~any(cellfun(@(t) numel(t) == 2 && iscell(t{2}) && any(cellfun(isJet, t{2}(:))), terms(:)));
            outer = nuga.calculus.Evaluation.active();
            jets = nuga.calculus.MultivectorJet.nested(truncation, values, terms, outer);
            obj.Truncation = jets{1}.Truncation;
            restore = onCleanup(@() nuga.calculus.Evaluation.active(outer));
            nuga.calculus.Evaluation.active(obj.Truncation);
            obj.Result = f(jets{:});
            clear restore
        end

        function d = derivative(obj, k)
            %DERIVATIVE Derivative k, the value for k = 0.
            %   It is zero if the function returned a constant. If the point already had derivatives, the result has them too.
            d = obj.part(obj.Result, k);
        end
    end

    methods (Access = private)
        function d = part(obj, x, k)
            %PART Derivative k of one result.
            t = obj.Truncation;
            if iscell(x)
                d = cellfun(@(r) obj.part(r, k), x, 'UniformOutput', false);
            elseif isa(x, 'nuga.calculus.MultivectorJet') || isa(x, 'nuga.calculus.ScalarJet')
                if x.Truncation ~= t                % it depends on the outer variables only
                    d = x;
                    if k > 0, d = x.Value * 0; end
                elseif isempty(t.Outer)
                    d = x.derivative(k);
                else
                    d = x.innerDerivative(k);
                    c = d.Coefficients;
                    if ~isnumeric(c), c = c.Values; end
                    if obj.HasPlainPoint && ~any(any(c(:, 2:end))), d = d.Value; end
                end
            elseif k == 0
                d = x;
            elseif isa(x, 'nuga.algebra.Multivector')
                d = x * 0;
            elseif isnumeric(x)
                d = 0;
            else
                error('nuga:TypeError', 'The function returned a %s, which has no derivative.', class(x));
            end
        end
    end

    methods (Static, Hidden)
        function t = active(t)
            %ACTIVE The truncation of the innermost function call in progress, or []. With an argument, it is set.
            persistent current
            if nargin > 0, current = t; end
            t = current;
        end
    end
end
