classdef (Hidden) ObjectNumbers
    %OBJECTNUMBERS Columns of points and directions, and the noise of several objects. For internal use.

    methods (Static)
        function X = columns(X, n)
            %COLUMNS The objects as the columns of a matrix with n rows.
            if iscell(X), X = cellfun(@(v) v(:), reshape(X, 1, []), 'UniformOutput', false); X = horzcat(X{:}); end
            X = double(X);
            if size(X, 1) ~= n && isvector(X), X = X(:); end
            if size(X, 1) ~= n, error('nuga:ValueError', 'Expected %d numbers for each object, one object in each column.', n); end
        end

        function X = units(X, n)
            %UNITS The directions as unit vectors.
            X = nuga.filtering.ObjectNumbers.columns(X, n);
            s = sqrt(sum(X .^ 2, 1));
            if any(s == 0), error('nuga:ValueError', 'A direction must not be zero.'); end
            X = X ./ s;
        end

        function R = noise(noise, numbers, count)
            %NOISE The covariance of all numbers from the one of the numbers of one object, or of all.
            if isa(noise, 'nuga.filtering.NoiseEstimate') || isa(noise, 'nuga.filtering.MappedNoise')
                if mod(numbers, noise.Dimension) == 0 || noise.Dimension == numbers * count, numbers = numbers * count; end
                R = nuga.filtering.Covariance.of(noise, numbers);
                return;
            end
            if isa(noise, 'nuga.filtering.Covariance'), n = noise.Dimension; elseif isscalar(noise) || isempty(noise), n = 0; else, n = size(noise, 1); if n == 1, n = numel(noise); end, end
            if n == numbers * count && count ~= 1, R = nuga.filtering.Covariance.of(noise, n); return; end
            one = repmat({nuga.filtering.Covariance.of(noise, numbers)}, 1, count);
            R = nuga.filtering.Covariance.join(one{:});
        end

        function frame = checkedFrame(frame)
            frame = char(frame);
            if ~any(strcmp(frame, {'body', 'world'})), error('nuga:ValueError', 'The frame is ''body'' or ''world''.'); end
        end
    end
end
