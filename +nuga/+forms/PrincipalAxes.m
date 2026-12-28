classdef PrincipalAxes < handle
    %PRINCIPALAXES The principal values and axes of a symmetric form, b(x, v_i) = lambda_i m(x, v_i) with m(v_i, v_j) = (i == j).
    %   a = b.principalAxes(m)
    %
    %     a.subspace(first, count)      the outer product of some axes in a row
    %     a.toForm(values)              the form with the same axes and other values
    %
    %   See also nuga.forms.BilinearForm.

    properties (SetAccess = private)
        Space
        Values      % the principal values as a column, in ascending order
        Vectors     % the axes, one in each column
    end

    properties (Access = private)
        Rows        % the inverse of Vectors
    end

    methods
        function obj = PrincipalAxes(space, values, vectors, rows)
            %PRINCIPALAXES For nuga.forms.BilinearForm.principalAxes.
            if nargin == 0, return; end
            obj.Space = space; obj.Values = values; obj.Vectors = vectors; obj.Rows = rows;
        end

        function s = subspace(obj, first, count)
            %SUBSPACE The outer product of count axes in a row (default 1), for example of those with equal values.
            if nargin < 3, count = 1; end
            if count < 1 || first < 1 || first + count - 1 > numel(obj.Values)
                error('nuga:ValueError', 'There are no such axes.');
            end
            s = obj.Space.subspace(obj.Vectors(:, first:first + count - 1), 1.0);
        end

        function b = toForm(obj, values)
            %TOFORM The form with the same axes and other values, or the original form.
            if nargin < 2, values = obj.Values; end
            if numel(values) ~= numel(obj.Values), error('nuga:ValueError', 'Expected one value for each axis.'); end
            B = obj.Rows.' * (values(:) .* obj.Rows);
            b = nuga.forms.BilinearForm(obj.Space, 0.5 * (B + B.'));
        end
    end
end
