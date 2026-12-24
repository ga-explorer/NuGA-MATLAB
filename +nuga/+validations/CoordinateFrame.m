classdef CoordinateFrame < handle
    %COORDINATEFRAME Transport between a representation's coordinates and the reference (Witt) coordinates.
    %   Port of cross_rep_common.CoordinateFrame. toWitt maps a representation's coordinates to
    %   the reference coordinates (H or the identity); fromWitt is its inverse (H'). Operators and
    %   2-tensors transport by the congruence H*A*H'; vectors and column matrices by H*x.
    %
    %   c = nuga.validations.CoordinateFrame(H)    (H = [] for the identity frame,
    %                                               nuga.validations.CrossRepCommon.IDENTITY_FRAME)

    properties (SetAccess = protected)
        Orientation = 1.0   % det(H) sign for a Hadamard frame, 1 for the identity: relates the two pseudoscalars
    end

    properties (Hidden, SetAccess = protected)
        To = []             % H, or [] for the identity (Python _to)
        From = []           % H', or [] for the identity (Python _from)
    end

    properties (Dependent)
        IsIdentity
    end

    methods
        function obj = CoordinateFrame(hadamard)
            %COORDINATEFRAME CoordinateFrame(H): the frame of the orthogonal matrix H ([] = identity).
            if nargin < 1 || isempty(hadamard)
                return;
            end
            obj.To = double(hadamard);
            obj.From = obj.To.';
            obj.Orientation = sign(det(obj.To));
        end

        function tf = get.IsIdentity(obj)
            tf = isempty(obj.To);
        end

        function y = toWitt(obj, x)
            %TOWITT H*x (x a column vector or a matrix of columns); x itself for the identity frame.
            y = double(x);
            if ~isempty(obj.To)
                y = obj.To * obj.asColumns(y);
            end
        end

        function y = fromWitt(obj, x)
            %FROMWITT H'*x; x itself for the identity frame.
            y = double(x);
            if ~isempty(obj.From)
                y = obj.From * obj.asColumns(y);
            end
        end

        function y = columnsToWitt(obj, x)
            %COLUMNSTOWITT Alias of toWitt (columns transport as vectors).
            y = obj.toWitt(x);
        end

        function y = columnsFromWitt(obj, x)
            %COLUMNSFROMWITT Alias of fromWitt.
            y = obj.fromWitt(x);
        end

        function y = operatorToWitt(obj, op)
            %OPERATORTOWITT H*A*H' (A itself for the identity frame).
            y = double(op);
            if ~isempty(obj.To)
                y = obj.To * y * obj.From;
            end
        end

        function y = operatorFromWitt(obj, op)
            %OPERATORFROMWITT H'*A*H (A itself for the identity frame).
            y = double(op);
            if ~isempty(obj.From)
                y = obj.From * y * obj.To;
            end
        end
    end

    methods (Hidden)
        function x = asColumns(obj, x)
            %ASCOLUMNS A row vector of length n is taken as the 1-D vector it stands for (a column).
            n = size(obj.To, 2);
            if size(x, 1) ~= n && isvector(x) && numel(x) == n
                x = x(:);
            end
        end
    end
end
