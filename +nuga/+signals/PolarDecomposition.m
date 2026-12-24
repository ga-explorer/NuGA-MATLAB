classdef PolarDecomposition
    %POLARDECOMPOSITION Lengths, angles and rotation planes of the columns of a signal.
    %   p = nuga.signals.PolarDecomposition(x, name, value, ...) for an n x T matrix x. With the
    %   reference axis e = e_r and the unit direction u of a column, c = u.'*e = cos(a),
    %   s = |u - c*e| = sin(a) and b = (u - c*e)/s, so u = c*e + s*b. The polar rotation of the
    %   column is the rotation by the angle a in the plane of e and b that takes e to u.
    %
    %   Options
    %     'Reference'            number r of the reference axis (default 1)
    %     'AntipodalTolerance'   largest s for which u counts as e or -e (default 1e-12)
    %     'ZeroTolerance'        largest length that counts as zero (default 0)
    %
    %   Properties (one column for each sample)
    %     Magnitudes, Cosines, Sines, Angles      1 x T
    %     PlaneVectors                            n x T vectors b, zero where they are not defined
    %     Status                                  1 x T, one of the constants
    %       REGULAR = 0      0 < a < pi: a unique rotation plane
    %       ZERO = 1         no direction
    %       ALIGNED = 2      u = e: the rotation is the identity
    %       ANTIPODAL = 3    u = -e: no unique rotation plane
    %
    %   s and b come from the coordinates other than r, so nothing cancels, and large or tiny
    %   vectors neither overflow nor underflow. Near -e the plane is ill-conditioned: the relative
    %   error of b is about eps/s.
    %
    %   See also nuga.signals.VectorSignals.

    properties (Constant)
        REGULAR = 0         % 0 < angle < pi
        ZERO = 1            % the zero vector
        ALIGNED = 2         % the direction e
        ANTIPODAL = 3       % the direction -e
    end

    properties (SetAccess = private)
        Reference           % number r of the reference axis
        Magnitudes          % 1 x T lengths
        Cosines             % 1 x T
        Sines               % 1 x T
        Angles              % 1 x T angles in [0, pi]
        PlaneVectors        % n x T unit vectors orthogonal to e
        Status              % 1 x T status codes
    end

    properties (Dependent)
        Count               % number T of samples
        Dimensions          % dimension n
    end

    methods
        function obj = PolarDecomposition(x, varargin)
            %POLARDECOMPOSITION PolarDecomposition(x, name, value, ...).
            o = nuga.signals.VectorSignals.options(varargin);
            x = nuga.signals.VectorSignals.signal(x, 'x');
            [n, ~] = size(x);
            r = o.Reference;
            if ~isscalar(r) || r < 1 || r > n || r ~= fix(r)
                error('nuga:ValueError', 'The reference axis must be a number from 1 to %d.', n);
            end
            if ~(o.AntipodalTolerance >= 0 && o.ZeroTolerance >= 0)
                error('nuga:ValueError', 'Tolerances must not be negative.');
            end
            scale = max(abs(x), [], 1);
            u = x ./ (scale + (scale == 0));
            len = sqrt(sum(u .^ 2, 1));
            magnitudes = len .* scale;
            w = u;
            w(r, :) = 0.0;
            rest = sqrt(sum(w .^ 2, 1));
            isZero = ~(magnitudes > o.ZeroTolerance);
            safe = len + (len == 0);
            c = min(max(u(r, :) ./ safe, -1.0), 1.0);
            s = min(rest ./ safe, 1.0);
            degenerate = ~isZero & s <= o.AntipodalTolerance;
            status = zeros(1, size(x, 2));
            status(degenerate & c > 0) = obj.ALIGNED;
            status(degenerate & ~(c > 0)) = obj.ANTIPODAL;
            status(isZero) = obj.ZERO;
            regular = status == obj.REGULAR;
            b = zeros(size(x));
            b(:, regular) = w(:, regular) ./ rest(:, regular);
            % Exact values in the degenerate cases keep the rotations exactly the identity
            c(status == obj.ALIGNED | isZero) = 1.0;
            c(status == obj.ANTIPODAL) = -1.0;
            s(~regular) = 0.0;
            magnitudes(isZero) = 0.0;
            obj.Reference = r;
            obj.Magnitudes = magnitudes;
            obj.Cosines = c;
            obj.Sines = s;
            obj.Angles = atan2(s, c);
            obj.PlaneVectors = b;
            obj.Status = status;
        end

        function T = get.Count(obj), T = numel(obj.Magnitudes); end
        function n = get.Dimensions(obj), n = size(obj.PlaneVectors, 1); end
    end

    methods (Hidden)
        function [c, s, b, active] = resolveAntipodal(obj, antipodal)
            %RESOLVEANTIPODAL Cosines, sines and planes with the rule for antipodal samples; active marks the samples that contribute.
            c = obj.Cosines;
            s = obj.Sines;
            b = obj.PlaneVectors;
            active = obj.Status ~= obj.ZERO;
            isAntipodal = obj.Status == obj.ANTIPODAL;
            isText = ischar(antipodal) || isa(antipodal, 'string');
            if isText && ~any(strcmp(antipodal, {'skip', 'raise'}))
                error('nuga:ValueError', 'Antipodal must be ''skip'', ''raise'' or a vector.');
            elseif ~any(isAntipodal)
                return;
            elseif isText && strcmp(antipodal, 'skip')
                active = active & ~isAntipodal;
            elseif isText
                error('nuga:ValueError', 'Sample %d points along the negative reference axis: the polar rotation has no unique plane.', ...
                    find(isAntipodal, 1));
            else
                q = double(antipodal(:));
                if numel(q) ~= obj.Dimensions || ~all(isfinite(q))
                    error('nuga:ValueError', 'The vector for antipodal samples must be a finite vector of the space.');
                end
                q(obj.Reference) = 0.0;
                if ~(norm(q) > 0)
                    error('nuga:ValueError', 'The vector for antipodal samples must not be parallel to the reference axis.');
                end
                b(:, isAntipodal) = q / norm(q) * ones(1, sum(isAntipodal));
            end
        end
    end
end
